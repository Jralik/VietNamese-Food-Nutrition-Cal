"""
nutrition_rule_engine.py
========================
Phase 5: Nutrition Rule Engine & Structured Facts Generator.

Implements a four-layer separated architecture:
  1. Data Layer: 12-nutrient canonical data (per 100g) from NIN & class_names.
  2. Reference Layer: Vietnamese RNI 2016 & Mifflin-St Jeor TDEE energy targets.
  3. Deterministic Rule Layer: 100% deterministic mathematical calculations,
     Atwater P:L:C energy balance, dual-coverage, and system-defined warnings.
  4. LLM Context Interface: Structured facts JSON contract for linguistic advisory.
"""

import os
import json
import math
import re
from typing import Dict, List, Any, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MAPPING_JSON_PATH = os.path.join(ROOT_DIR, "data", "vietfood68_nin_mapping.json")

# ---------------------------------------------------------------------------
# Reference Layer: Vietnamese RNI 2016 & Activity Factors
# ---------------------------------------------------------------------------

RNI_2016_METADATA = {
    "source": "Bộ Y Tế / Viện Dinh Dưỡng Quốc Gia Việt Nam",
    "guideline": "Nhu Cầu Dinh Dưỡng Khuyến Nghị Cho Người Việt Nam (RNI 2016)",
    "target_demographic": "Người trưởng thành 19-50 tuổi",
    "provenance_standard": "RNI 2016 Table 2.1 & 3.4 (NXB Y Học Hà Nội)"
}

# Daily reference intakes by biological sex (Adults 19-50 years)
# Sodium limit: 2000 mg/day (WHO & Viện Dinh Dưỡng)
# Cholesterol limit: 300 mg/day (Khuyến cáo tim mạch quốc gia)
RNI_ADULT_REFERENCE = {
    "male": {
        "Protein_g": 60.0,
        "Calcium_mg": 800.0,
        "Iron_mg": 11.0,
        "Zinc_mg": 10.0,
        "Sodium_max_mg": 2000.0,
        "Cholesterol_max_mg": 300.0,
        "Sugar_max_g": 50.0,
        "Salt_max_g": 5.0, # Equivalent to ~2000mg Na
    },
    "female": {
        "Protein_g": 50.0,
        "Calcium_mg": 800.0,
        "Iron_mg": 18.0, # Higher iron requirement for women of childbearing age
        "Zinc_mg": 8.0,
        "Sodium_max_mg": 2000.0,
        "Cholesterol_max_mg": 300.0,
        "Sugar_max_g": 50.0,
        "Salt_max_g": 5.0,
    }
}

# Standard Physical Activity Level (PAL) multipliers
ACTIVITY_MULTIPLIERS = {
    "sedentary": 1.2,           # Ít vận động (nhân viên văn phòng)
    "lightly_active": 1.375,    # Vận động nhẹ (tập luyện 1-3 ngày/tuần)
    "moderately_active": 1.55,  # Vận động vừa (tập luyện 3-5 ngày/tuần)
    "very_active": 1.725,       # Vận động nhiều (tập luyện 6-7 ngày/tuần)
    "extra_active": 1.9,        # Vận động nặng (lao động chân tay/vận động viên)
}

# Goal calorie adjustments
GOAL_CALORIE_ADJUSTMENT = {
    "lose": -500.0,     # Giảm cân an toàn (~0.5 kg/tuần)
    "maintain": 0.0,    # Giữ cân
    "gain": +500.0,     # Tăng cân / Tăng cơ
}

# Vietnamese National Recommended Macro Distribution (% of total macro energy)
# Viện Dinh Dưỡng: Protein 13-20%, Lipid 20-25%, Glucid 55-65%
NATIONAL_MACRO_RATIO_RANGE = {
    "protein_pct": (13.0, 20.0),
    "fat_pct": (20.0, 25.0),
    "carbs_pct": (55.0, 65.0),
}


# ---------------------------------------------------------------------------
# In-Memory Cache of VietFood68 NIN Mapping Provenance
# ---------------------------------------------------------------------------
_MAPPING_CACHE: Optional[Dict[str, dict]] = None

def _load_mapping_cache() -> Dict[str, dict]:
    global _MAPPING_CACHE
    if _MAPPING_CACHE is not None:
        return _MAPPING_CACHE

    _MAPPING_CACHE = {}
    if os.path.exists(MAPPING_JSON_PATH):
        try:
            with open(MAPPING_JSON_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            for m in data.get("mappings", []):
                name = m.get("full_name", "")
                if name:
                    _MAPPING_CACHE[name] = m
        except Exception as e:
            print(f"[RuleEngine] Warning loading mapping cache: {e}")
    return _MAPPING_CACHE


# ---------------------------------------------------------------------------
# Layer 2: Mifflin-St Jeor TDEE & Energy Target Engine
# ---------------------------------------------------------------------------

def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    """Calculate Body Mass Index (kg/m^2). Descriptive metadata only."""
    if height_cm <= 0 or weight_kg <= 0:
        return 0.0
    h_m = height_cm / 100.0
    return round(weight_kg / (h_m * h_m), 1)


def calculate_bmr_mifflin_st_jeor(weight_kg: float, height_cm: float, age: int, sex: str) -> float:
    """
    Calculate Basal Metabolic Rate (BMR) using Mifflin-St Jeor equation.
    Strictly physiological equation based on weight, height, age, and sex.
    """
    sex_norm = sex.lower().strip()
    if sex_norm == "male":
        bmr = (10.0 * weight_kg) + (6.25 * height_cm) - (5.0 * age) + 5.0
    elif sex_norm == "female":
        bmr = (10.0 * weight_kg) + (6.25 * height_cm) - (5.0 * age) - 161.0
    else:
        raise ValueError(f"sex must be 'male' or 'female', got {sex}")
    return round(bmr, 1)


def calculate_daily_energy_target(user_profile: dict) -> Tuple[float, float, float]:
    """
    Calculate (BMR, TDEE, Daily_Energy_Target_kcal).
    Disentangles Energy Target from Micronutrient RDA.
    """
    w = float(user_profile.get("weight_kg", user_profile.get("weight", 65.0)))
    h = float(user_profile.get("height_cm", user_profile.get("height", 170.0)))
    age = int(user_profile.get("age", 25))
    sex = str(user_profile.get("sex", "female")).lower().strip()
    act = user_profile.get("activity_level", user_profile.get("activity_factor", 1.2))
    goal = str(user_profile.get("goal", "maintain")).lower().strip()

    # Determine activity factor
    if isinstance(act, (int, float)):
        act_factor = float(act)
    else:
        act_factor = ACTIVITY_MULTIPLIERS.get(str(act), 1.2)

    bmr = calculate_bmr_mifflin_st_jeor(w, h, age, sex)
    tdee = round(bmr * act_factor, 1)

    adj = GOAL_CALORIE_ADJUSTMENT.get(goal, 0.0)
    target_kcal = max(1200.0, round(tdee + adj, 1))

    return bmr, tdee, target_kcal


# ---------------------------------------------------------------------------
# Layer 3: Deterministic Rule Calculations & Warning Engine
# ---------------------------------------------------------------------------

def calculate_atwater_macro_energy(protein_g: float, fat_g: float, carbs_g: float) -> Tuple[float, Dict[str, float]]:
    """
    Calculate macronutrient energy using standard Atwater factors (4 - 9 - 4 kcal/g).
    To avoid discrepancy where sum != 100%, P:L:C distribution is strictly evaluated
    using macro energy as denominator: E_macro = 4*P + 9*F + 4*C.
    """
    p_kcal = max(0.0, protein_g * 4.0)
    f_kcal = max(0.0, fat_g * 9.0)
    c_kcal = max(0.0, carbs_g * 4.0)
    e_macro = p_kcal + f_kcal + c_kcal

    if e_macro > 0.0:
        p_pct = round((p_kcal / e_macro) * 100.0, 1)
        f_pct = round((f_kcal / e_macro) * 100.0, 1)
        c_pct = round((c_kcal / e_macro) * 100.0, 1)
    else:
        p_pct, f_pct, c_pct = 0.0, 0.0, 0.0

    return round(e_macro, 1), {
        "protein_energy_pct": p_pct,
        "fat_energy_pct": f_pct,
        "carbs_energy_pct": c_pct,
    }


def evaluate_system_warnings(meal_nutrition: dict, e_macro_kcal: float, macro_pct: dict) -> List[Dict[str, Any]]:
    """
    Deterministic System-Defined Warning Engine.
    Evaluates well-defined thresholds without external AI/LLM intervention.
    """
    warnings = []

    sodium_mg = meal_nutrition.get("Sodium", 0.0) or 0.0
    cholesterol_mg = meal_nutrition.get("Cholesterol", 0.0) or 0.0
    saturates_g = meal_nutrition.get("Saturates", 0.0) or 0.0

    # 1. Sodium warnings
    if sodium_mg > 2000.0:
        warnings.append({
            "code": "SODIUM_EXCEEDS_DAILY_LIMIT",
            "severity": "HIGH",
            "message": f"Hàm lượng Natri trong bữa ăn ({sodium_mg:.0f} mg) vượt ngưỡng giới hạn tối đa cả ngày (2.000 mg theo khuyến nghị Viện Dinh Dưỡng / WHO).",
            "value": round(sodium_mg, 1),
            "threshold": 2000.0,
            "unit": "mg"
        })
    elif sodium_mg > 1000.0:
        warnings.append({
            "code": "SODIUM_OVER_HALF_DAILY_LIMIT",
            "severity": "MEDIUM",
            "message": f"Hàm lượng Natri ({sodium_mg:.0f} mg) chiếm hơn 50% giới hạn tối đa cả ngày (ngưỡng cảnh báo hệ thống > 1.000 mg).",
            "value": round(sodium_mg, 1),
            "threshold": 1000.0,
            "unit": "mg"
        })

    # 2. Cholesterol warning
    if cholesterol_mg > 200.0:
        warnings.append({
            "code": "CHOLESTEROL_OVER_66PCT_DAILY_LIMIT",
            "severity": "MEDIUM",
            "message": f"Hàm lượng Cholesterol ({cholesterol_mg:.0f} mg) chiếm hơn 66% ngưỡng tham chiếu ngày (300 mg).",
            "value": round(cholesterol_mg, 1),
            "threshold": 200.0,
            "unit": "mg"
        })

    # 3. Saturated Fat warning (with defensive E = 0 check)
    if e_macro_kcal > 0.0:
        sat_kcal = saturates_g * 9.0
        sat_pct = (sat_kcal / e_macro_kcal) * 100.0
        if sat_pct > 10.0:
            warnings.append({
                "code": "SATURATED_FAT_HIGH",
                "severity": "MEDIUM",
                "message": f"Chất béo bão hòa cung cấp {sat_pct:.1f}% tổng năng lượng bữa ăn (vượt khuyến nghị < 10% năng lượng).",
                "value": round(sat_pct, 1),
                "threshold": 10.0,
                "unit": "%"
            })

    # 4. Macro balance reference flag (descriptive reference for single meal)
    p_pct = macro_pct.get("protein_energy_pct", 0.0)
    f_pct = macro_pct.get("fat_energy_pct", 0.0)
    c_pct = macro_pct.get("carbs_energy_pct", 0.0)

    p_low, p_high = NATIONAL_MACRO_RATIO_RANGE["protein_pct"]
    f_low, f_high = NATIONAL_MACRO_RATIO_RANGE["fat_pct"]
    c_low, c_high = NATIONAL_MACRO_RATIO_RANGE["carbs_pct"]

    if e_macro_kcal > 50.0: # Only flag meals with substantial calories
        if not (p_low <= p_pct <= p_high and f_low <= f_pct <= f_high and c_low <= c_pct <= c_high):
            warnings.append({
                "code": "MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE",
                "severity": "LOW",
                "message": f"Tỷ lệ sinh năng lượng P:L:C ({p_pct:.0f}% : {f_pct:.0f}% : {c_pct:.0f}%) lệch ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Cờ tham chiếu mô tả cơ cấu năng lượng bữa ăn, không phải chẩn đoán mất cân bằng của toàn bộ chế độ ăn.",
                "value": f"{p_pct:.0f}:{f_pct:.0f}:{c_pct:.0f}",
                "threshold": "13-20:20-25:55-65",
                "unit": "%"
            })

    return warnings


# ---------------------------------------------------------------------------
# Layer 1 & 2: Structured Nutrition Facts Builder with Item-Level Provenance
# ---------------------------------------------------------------------------

def build_structured_facts(
    meal_nutrition: Dict[str, float],
    user_profile: Optional[Dict[str, Any]] = None,
    detected_items: Optional[Any] = None,
    rda_override: Optional[Any] = None
) -> Dict[str, Any]:
    """
    Builds the authoritative Structured Nutrition Facts JSON payload.
    This object is the ONLY context provided to the LLM.
    
    Adheres strictly to the architectural contract:
      - All numbers, ratios, and warnings are calculated deterministically.
      - Item-level facts contain full data lineage:
        portion_g -> nutrition_per_100g -> source_id -> NIN.
      - Supports both new signatures and legacy callers:
        build_structured_facts(meal_nutrition, user_profile, rda, detected_foods)
    """
    if user_profile is None:
        user_profile = {
            "age": 25,
            "sex": "female",
            "height_cm": 170.0,
            "weight_kg": 65.0,
            "activity_level": "sedentary",
            "goal": "maintain"
        }

    # Handle legacy parameter swap: (meal_nutrition, user_profile, rda, detected_foods)
    if isinstance(detected_items, dict) and any(k in detected_items for k in ("Calories", "Protein", "Calcium", "Iron", "Zinc")):
        actual_rda = detected_items
        actual_items = rda_override
    else:
        actual_rda = rda_override if isinstance(rda_override, dict) else None
        actual_items = detected_items

    sex = str(user_profile.get("sex", "female")).lower().strip()
    if sex not in ("male", "female"):
        sex = "female"
    age = int(user_profile.get("age", 25))

    # Energy calculations
    bmr, tdee, daily_energy_target_kcal = calculate_daily_energy_target(user_profile)
    bmi = calculate_bmi(
        float(user_profile.get("weight_kg", user_profile.get("weight", 65.0))),
        float(user_profile.get("height_cm", user_profile.get("height", 170.0)))
    )

    # Reference values
    ref_values = RNI_ADULT_REFERENCE.get(sex, RNI_ADULT_REFERENCE["female"])

    # Extract 12 canonical nutrients
    calories = float(meal_nutrition.get("Calories", 0.0) or 0.0)
    protein = float(meal_nutrition.get("Protein", 0.0) or 0.0)
    fat = float(meal_nutrition.get("Fat", 0.0) or 0.0)
    carbs = float(meal_nutrition.get("Carbs", 0.0) or 0.0)
    saturates = float(meal_nutrition.get("Saturates", 0.0) or 0.0)
    sugar = float(meal_nutrition.get("Sugar", 0.0) or 0.0)
    salt = float(meal_nutrition.get("Salt", 0.0) or 0.0) # Salt equivalent
    sodium = float(meal_nutrition.get("Sodium", 0.0) or 0.0)
    calcium = float(meal_nutrition.get("Calcium", 0.0) or 0.0)
    iron = float(meal_nutrition.get("Iron", 0.0) or 0.0)
    zinc = float(meal_nutrition.get("Zinc", 0.0) or 0.0)
    cholesterol = float(meal_nutrition.get("Cholesterol", 0.0) or 0.0)

    # Calculate Atwater macro energy and balance
    e_macro_kcal, macro_pct = calculate_atwater_macro_energy(protein, fat, carbs)

    # Energy coverage
    energy_coverage_pct = round((calories / daily_energy_target_kcal) * 100.0, 1) if daily_energy_target_kcal > 0 else 0.0

    # Micronutrient coverages against RNI 2016
    ca_ref = ref_values["Calcium_mg"]
    fe_ref = ref_values["Iron_mg"]
    zn_ref = ref_values["Zinc_mg"]
    p_ref = ref_values["Protein_g"]

    micronutrient_coverage = {
        "protein_pct_rni": round((protein / p_ref) * 100.0, 1) if p_ref > 0 else 0.0,
        "calcium_pct_rni": round((calcium / ca_ref) * 100.0, 1) if ca_ref > 0 else 0.0,
        "iron_pct_rni": round((iron / fe_ref) * 100.0, 1) if fe_ref > 0 else 0.0,
        "zinc_pct_rni": round((zinc / zn_ref) * 100.0, 1) if zn_ref > 0 else 0.0,
    }

    # Evaluate Warnings
    warnings = evaluate_system_warnings(meal_nutrition, e_macro_kcal, macro_pct)

    # Build item-level facts with lineage
    mapping_cache = _load_mapping_cache()
    items_fact_list = []

    # Try importing runtime projection class_names for fallback
    runtime_class_lookup = {}
    try:
        from class_names import class_names
        for c in class_names:
            runtime_class_lookup[c["name"]] = c
    except ImportError:
        pass

    # Normalize actual_items to list of item dicts
    item_input_list = []
    legacy_detected_foods = {}
    if isinstance(actual_items, dict):
        legacy_detected_foods = actual_items
        for fname, count in actual_items.items():
            val = float(count) if isinstance(count, (int, float)) and not isinstance(count, bool) else 1.0
            item_input_list.append({"name": fname, "portion_g": 100.0 * val})
    elif isinstance(actual_items, list):
        item_input_list = actual_items
        legacy_detected_foods = {
            (it.get("name") or it.get("class_name") or f"item_{i}"): 1
            for i, it in enumerate(actual_items)
        }

    for it in item_input_list:
        name = it.get("class_name") or it.get("name") or it.get("class") or "Unknown"
        portion_g = float(it.get("mass_g") or it.get("portion_g") or 0.0)

        # Lookup mapping details
        m_info = mapping_cache.get(name)
        rt_info = runtime_class_lookup.get(name, {})

        # Source & Provenance determination (strict 3-way distinction: verified_nin, literature_fallback, non_food)
        if name == "Con nguoi (Human)":
            source = "non_food"
            source_id = "non_food_background"
            mapping_strategy = "Unmapped"
            mapping_conf = 1.0
            provenance_status = "non_food"
            serving_size = 0.0
        elif "Banh khot" in name or "Cao lau" in name:
            source = "literature_fallback"
            source_id = "literature_recipe_fallback"
            mapping_strategy = "Unmapped"
            mapping_conf = 0.8
            provenance_status = "literature_fallback"
            serving_size = float(m_info.get("serving_size_g", 100.0) if m_info else rt_info.get("serving_size_g", 100.0))
        elif m_info:
            primary = m_info.get("primary_match") or {}
            source = "vn_nin_2017" if primary.get("source_type") in ("dish", "ingredient") else "literature_fallback"
            source_id = primary.get("nin_food_id") or "fallback_composite"
            mapping_strategy = str(m_info.get("mapping_type", "approximate")).capitalize()
            mapping_conf = 1.0 if mapping_strategy == "Direct" else (0.8 if mapping_strategy == "Approximate" else 0.5)
            provenance_status = "verified_nin"
            serving_size = float(m_info.get("serving_size_g", 100.0))
        else:
            source = "vn_nin_2017"
            source_id = "fallback_ref"
            mapping_strategy = "Approximate"
            mapping_conf = 0.8
            provenance_status = "verified_nin"
            serving_size = float(rt_info.get("serving_size_g", 100.0))

        # Nutrition per 100g lookup
        n_100g = rt_info.get("nutrition_per_100g", {})
        n_portion = it.get("nutrition") or {
            k: round(v * (portion_g / 100.0), 1) for k, v in n_100g.items()
        }

        items_fact_list.append({
            "name": name,
            "portion_g": round(portion_g, 1),
            "nutrition_per_100g": n_100g,
            "nutrition_estimate": n_portion,
            "source": source,
            "source_id": source_id,
            "mapping_strategy": mapping_strategy,
            "mapping_confidence": mapping_conf,
            "mapping_confidence_semantics": "semantic_mapping_confidence",
            "serving_size_g": serving_size,
            "provenance_status": provenance_status
        })

    target_protein_g = float(
        actual_rda["Protein"]
        if (actual_rda and actual_rda.get("Protein") is not None)
        else ref_values.get("Protein_g", 50.0)
    )
    rem_kcal = max(0.0, round(daily_energy_target_kcal - calories, 1))
    rem_protein = max(0.0, round(target_protein_g - protein, 1))
    exclude_names = {
        (it.get("class_name") or it.get("name") or "")
        for it in item_input_list
    }
    next_meal_suggestions = suggest_next_meals(
        remaining_kcal=rem_kcal,
        remaining_protein_g=rem_protein,
        goal=user_profile.get("goal", "maintain"),
        exclude_dishes=exclude_names,
        limit=3,
    )

    # Construct the final Structured Facts schema
    structured_facts = {
        "schema_version": "5.0.0",
        "user_profile": {
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "bmr_kcal": bmr,
            "tdee_kcal": tdee,
            "daily_energy_target_kcal": daily_energy_target_kcal,
            "goal": user_profile.get("goal", "maintain")
        },
        "remaining_daily_budget": {
            "daily_target_kcal": daily_energy_target_kcal,
            "consumed_kcal": round(calories, 1),
            "remaining_kcal": rem_kcal,
            "remaining_protein_g": rem_protein,
            "target_protein_g": round(target_protein_g, 1),
            "user_goal": user_profile.get("goal", "maintain")
        },
        "next_meal_suggestions": next_meal_suggestions,
        "meal_summary": {
            "energy_kcal": round(calories, 1),
            "energy_coverage_pct": energy_coverage_pct,
            "atwater_macro_energy_kcal": e_macro_kcal,
            "macro_energy_balance": macro_pct,
            "macronutrients": {
                "protein_g": round(protein, 1),
                "fat_g": round(fat, 1),
                "carbs_g": round(carbs, 1),
                "saturates_g": round(saturates, 1),
                "sugar_g": round(sugar, 1),
                "salt_equivalent_g": round(salt, 2)
            },
            "micronutrients": {
                "sodium_mg": round(sodium, 1),
                "calcium_mg": round(calcium, 1),
                "iron_mg": round(iron, 2),
                "zinc_mg": round(zinc, 2),
                "cholesterol_mg": round(cholesterol, 1)
            },
            "rni_micronutrient_coverage": micronutrient_coverage
        },
        "system_warnings": warnings,
        "detected_items": items_fact_list,
        "reference_metadata": RNI_2016_METADATA,
        # Backward compatibility section for old callers
        "detected_foods": legacy_detected_foods,
        "user_goal": user_profile.get("goal", "maintain"),
        "deficits": {
            k: {
                "consumed": meal_nutrition.get(k, 0),
                "target": (actual_rda.get(k) if actual_rda and k in actual_rda else ref_values.get(f"{k}_g", 50.0)),
                "pct": round((meal_nutrition.get(k, 0) / (actual_rda.get(k) if actual_rda and k in actual_rda else ref_values.get(f"{k}_g", 50.0))) * 100, 1)
            }
            for k in ["Protein"] if micronutrient_coverage["protein_pct_rni"] < 80.0
        },
        "excesses": {
            "Sodium": {
                "consumed": sodium,
                "target": 2000.0,
                "pct": round((sodium / 2000.0) * 100, 1)
            }
        } if sodium > 2000.0 else {},
        "on_target": ["Protein"] if micronutrient_coverage["protein_pct_rni"] >= 80.0 else []
    }

    return structured_facts


# Authentic Vietnamese meal templates backed strictly by class_names.py (NIN DB).
# Format: (display_name_vi, [(class_name_key, grams), ...], category_tag)
_VIET_MEAL_TEMPLATES: List[Tuple[str, List[Tuple[str, float]], str]] = [
    ("Cơm + Cá + Canh rau", [("Com (Rice)", 150.0), ("Ca (Fish)", 150.0), ("Canh (Soup)", 250.0)], "balanced"),
    ("Cơm + Thịt gà + Rau xanh", [("Com (Rice)", 150.0), ("Thit ga (Chicken)", 150.0), ("Rau (Vegetables)", 100.0)], "high_protein"),
    ("Cơm + Thịt bò + Bông cải", [("Com (Rice)", 150.0), ("Thit bo (Beef)", 150.0), ("Bong cai (Cauliflower)", 100.0)], "high_protein"),
    ("Cơm + Thịt heo nạc + Canh", [("Com (Rice)", 150.0), ("Thit heo (Pork)", 150.0), ("Canh (Soup)", 250.0)], "balanced"),
    ("Phở (1 tô 450g)", [("Pho (Vietnamese noodle soup)", 450.0)], "noodle_soup"),
    ("Bún bò Huế (1 tô 450g)", [("Bun bo Hue (Hue beef noodle soup)", 450.0)], "noodle_soup"),
    ("Bún riêu cua (1 tô 450g)", [("Bun rieu (Crab noodle soup)", 450.0)], "noodle_soup"),
    ("Hủ tiếu (1 tô 450g)", [("Hu tieu (Clear rice noodle soup)", 450.0)], "noodle_soup"),
    ("Bún chả cá (1 tô 450g)", [("Bun cha ca (Fish cake noodle soup)", 450.0)], "noodle_soup"),
    ("Cơm tấm (300g)", [("Com tam (Broken rice)", 300.0)], "rice_plate"),
    ("Bún chả (300g)", [("Bun cha (Grilled pork with vermicelli)", 300.0)], "rice_plate"),
    ("Canh khổ qua nhồi thịt (1 tô 450g)", [("Kho qua thit (Stuffed bitter melon soup)", 450.0)], "light_protein"),
    ("Súp cua (1 tô 450g)", [("Sup cua (Crab soup)", 450.0)], "light_protein"),
    ("Gỏi cuốn (150g)", [("Goi cuon (Fresh spring rolls)", 150.0)], "light"),
    ("Đậu hũ + Rau xanh", [("Dau hu (Tofu)", 150.0), ("Rau (Vegetables)", 150.0)], "light_protein"),
    ("Salad + Trứng luộc", [("Salad (Salad)", 150.0), ("Trung (Egg)", 100.0)], "light"),
    ("Rau luộc + Canh thanh đạm", [("Rau (Vegetables)", 150.0), ("Canh (Soup)", 250.0)], "ultra_light"),
]


def _compute_template_macros(
    parts: List[Tuple[str, float]],
    cn_lookup: Dict[str, Dict[str, Any]],
) -> Optional[Tuple[int, float, float, float, float]]:
    tot_g = tot_kcal = tot_p = tot_f = tot_c = 0.0
    for p_cls, grams in parts:
        c_info = cn_lookup.get(p_cls)
        if not c_info:
            return None
        n100 = c_info.get("nutrition_per_100g") or {}
        if not n100:
            serv_g = float(c_info.get("serving_size_g") or 100.0)
            n_serv = c_info.get("nutrition") or {}
            scale = grams / max(serv_g, 1.0)
            tot_kcal += float(n_serv.get("Calories", 0.0) or 0.0) * scale
            tot_p += float(n_serv.get("Protein", 0.0) or 0.0) * scale
            tot_f += float(n_serv.get("Fat", 0.0) or 0.0) * scale
            tot_c += float(n_serv.get("Carbs", 0.0) or 0.0) * scale
        else:
            factor = grams / 100.0
            tot_kcal += float(n100.get("Calories", 0.0) or 0.0) * factor
            tot_p += float(n100.get("Protein", 0.0) or 0.0) * factor
            tot_f += float(n100.get("Fat", 0.0) or 0.0) * factor
            tot_c += float(n100.get("Carbs", 0.0) or 0.0) * factor
        tot_g += grams
    return int(round(tot_g)), round(tot_kcal, 1), round(tot_p, 1), round(tot_f, 1), round(tot_c, 1)


_COMP_BREAKDOWN_LABELS = {
    "Com (Rice)": ("cơm", lambda g: "1 chén" if 130 <= g <= 170 else ("1,5 chén" if g > 170 else "2/3 chén")),
    "Ca (Fish)": ("cá", None),
    "Thit ga (Chicken)": ("thịt/ức gà", None),
    "Thit bo (Beef)": ("thịt bò", None),
    "Thit heo (Pork)": ("thịt heo nạc", None),
    "Canh (Soup)": ("canh rau", lambda g: "1 tô nhỏ"),
    "Rau (Vegetables)": ("rau xanh", None),
    "Bong cai (Cauliflower)": ("bông cải", None),
    "Dau hu (Tofu)": ("đậu hũ", lambda g: "≈ 1,5 bìa" if 130 <= g <= 170 else None),
    "Trung (Egg)": ("trứng luộc", lambda g: f"≈ {max(1, int(round(g / 50.0)))} quả"),
    "Salad (Salad)": ("salad rau", None),
}


def _format_components_detail(parts: List[Tuple[str, float]]) -> str:
    """Biểu diễn định lượng rõ từng thành phần trong món (g + chén/tô/quả dễ hình dung)."""
    if len(parts) <= 1:
        return ""
    bits: List[str] = []
    for p_cls, grams in parts:
        g_int = int(round(grams))
        vi_name, unit_fn = _COMP_BREAKDOWN_LABELS.get(p_cls, (p_cls.split("(")[0].strip().lower(), None))
        unit_hint = unit_fn(grams) if unit_fn else None
        if unit_hint:
            bits.append(f"{g_int}g {vi_name} ({unit_hint})")
        else:
            bits.append(f"{g_int}g {vi_name}")
    return " + ".join(bits)


def _all_meal_candidates(
    remaining_kcal: float,
    goal: str,
    exclude_dishes: Optional[set] = None,
) -> List[Dict[str, Any]]:
    try:
        from class_names import class_names
    except ImportError:
        return []
    cn_lookup = {c["name"]: c for c in class_names}
    excluded = {str(x).strip().lower() for x in (exclude_dishes or set()) if x}
    out: List[Dict[str, Any]] = []
    for title_vi, parts, tag in _VIET_MEAL_TEMPLATES:
        if any(p_cls.lower() in excluded for p_cls, _ in parts):
            continue
        macros = _compute_template_macros(parts, cn_lookup)
        if not macros:
            continue
        tot_g, tot_kcal, tot_p, tot_f, tot_c = macros
        if tot_kcal <= 0 or tot_kcal > remaining_kcal:
            continue
        out.append({
            "name": title_vi,
            "portion_g": tot_g,
            "components_detail": _format_components_detail(parts),
            "calories_kcal": tot_kcal,
            "protein_g": tot_p,
            "fat_g": tot_f,
            "carbs_g": tot_c,
            "tag": tag,
            "classes": [p for p, _ in parts],
        })
    return out


def suggest_next_meals(
    remaining_kcal: float,
    remaining_protein_g: float,
    goal: str = "maintain",
    exclude_dishes: Optional[set] = None,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Deterministically select authentic Vietnamese single-meal options from class_names.py
    that fit the remaining daily calorie and protein budget without excessive protein."""
    if remaining_kcal <= 80:
        return [{
            "name": "Rau xanh luộc / Dưa leo ăn nhẹ",
            "portion_g": 150,
            "calories_kcal": 35.0,
            "protein_g": 3.0,
            "fat_g": 0.3,
            "carbs_g": 5.0,
            "note": "Ngân sách calo còn lại rất ít — chỉ nên bổ sung rau xanh và nước lọc.",
        }]

    cands = _all_meal_candidates(remaining_kcal, goal, exclude_dishes=exclude_dishes)
    if not cands:
        return []

    if remaining_protein_g <= 12.0:
        light_cands = [m for m in cands if m["protein_g"] <= max(18.0, remaining_protein_g + 6.0)]
        if light_cands:
            cands = light_cands

    # If budget spans 2 meals, target ~45-55% of remaining budget per single meal option
    multi_meal = remaining_kcal >= 700.0 and remaining_protein_g >= 24.0
    target_meal_kcal = (
        min(580.0, max(320.0, remaining_kcal * 0.42))
        if remaining_kcal >= 850.0
        else min(remaining_kcal * 0.95, 550.0)
    )
    max_meal_kcal = min(remaining_kcal, target_meal_kcal + 180.0)
    target_meal_p = remaining_protein_g * (0.52 if multi_meal else 0.88)

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for m in cands:
        if m["calories_kcal"] > max_meal_kcal and len(cands) > limit:
            continue
        kcal_diff = abs(m["calories_kcal"] - target_meal_kcal) / max(target_meal_kcal, 1.0)
        p_excess = max(0.0, m["protein_g"] - max(remaining_protein_g + 4.0, 10.0))
        p_diff = abs(m["protein_g"] - target_meal_p) / max(target_meal_p, 10.0)
        goal_bonus = 0.0
        if goal == "lose" and m["fat_g"] <= 14.0 and m["tag"] in ("light_protein", "balanced", "light"):
            goal_bonus += 0.35
        elif goal == "gain" and m["protein_g"] >= 22.0 and p_excess == 0:
            goal_bonus += 0.35
        elif goal == "maintain" and m["tag"] in ("balanced", "high_protein", "noodle_soup"):
            goal_bonus += 0.25

        score = (1.0 - 0.65 * kcal_diff - 0.55 * p_diff) - p_excess * 0.08 + goal_bonus
        clean = {k: v for k, v in m.items() if k not in ("tag", "classes")}
        scored.append((score, clean))

    if not scored:
        for m in cands:
            clean = {k: v for k, v in m.items() if k not in ("tag", "classes")}
            scored.append((1.0 - abs(m["protein_g"] - target_meal_p) * 0.05, clean))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:limit]]


def plan_remaining_meals(
    remaining_kcal: float,
    remaining_protein_g: float,
    goal: str = "maintain",
    exclude_dishes: Optional[set] = None,
    limit: int = 3,
) -> Dict[str, Any]:
    """Lập cả danh sách lựa chọn đơn ('hoặc') lẫn cặp 2 bữa cân đối không vượt quá mục tiêu Protein."""
    single_opts = suggest_next_meals(
        remaining_kcal, remaining_protein_g, goal=goal, exclude_dishes=exclude_dishes, limit=limit
    )
    protein_status = "done" if remaining_protein_g <= 12.0 else ("low" if remaining_protein_g < 22.0 else "normal")

    two_meal_plan: List[Dict[str, Any]] = []
    if remaining_kcal >= 680.0 and remaining_protein_g >= 20.0:
        pool = _all_meal_candidates(remaining_kcal, goal, exclude_dishes=exclude_dishes)
        best_score = -1e9
        best_pair: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
        for i, m1 in enumerate(pool):
            for j in range(i + 1, len(pool)):
                m2 = pool[j]
                sum_k = m1["calories_kcal"] + m2["calories_kcal"]
                sum_p = m1["protein_g"] + m2["protein_g"]
                if sum_k > remaining_kcal:
                    continue
                # Avoid repeating exact same primary protein (e.g. pork twice or rice+meat twice unless distinct)
                overlap = set(m1["classes"]) & set(m2["classes"]) - {"Com (Rice)", "Rau (Vegetables)", "Canh (Soup)"}
                if overlap:
                    continue
                over_p = max(0.0, sum_p - remaining_protein_g)
                if over_p > 10.0:
                    continue
                under_p = max(0.0, remaining_protein_g - sum_p)
                kcal_ratio = sum_k / max(remaining_kcal, 1.0)
                kcal_score = 1.0 - abs(kcal_ratio - 0.78)
                prot_score = 1.4 - (under_p * 0.04 + over_p * 0.14)
                lose_bonus = 0.25 if (goal == "lose" and (m1["fat_g"] + m2["fat_g"]) <= 34.0) else 0.0
                sc = kcal_score + prot_score + lose_bonus
                if sc > best_score:
                    best_score = sc
                    best_pair = (m1, m2)

        if best_pair:
            two_meal_plan = [
                {k: v for k, v in best_pair[0].items() if k not in ("tag", "classes")},
                {k: v for k, v in best_pair[1].items() if k not in ("tag", "classes")},
            ]

    pair_kcal = round(sum(m["calories_kcal"] for m in two_meal_plan), 1) if two_meal_plan else 0.0
    pair_prot = round(sum(m["protein_g"] for m in two_meal_plan), 1) if two_meal_plan else 0.0

    # Nếu mức thiếu calo & protein lớn (thường khi vừa ăn bữa nhẹ < 250 kcal -> còn >= 1150 kcal & >= 72g protein),
    # 2 bữa đơn thuần chỉ đạt ~74g Protein (thiếu > 16g). Tìm phương án 3 bữa cân đối đạt sát mục tiêu Protein!
    multi_meal_plan: List[Dict[str, Any]] = list(two_meal_plan)
    if remaining_kcal >= 1150.0 and (remaining_protein_g - pair_prot) >= 14.0:
        pool = _all_meal_candidates(remaining_kcal, goal, exclude_dishes=exclude_dishes)
        best_3_score = -1e9
        best_3: Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = None
        for i, m1 in enumerate(pool):
            for j in range(i + 1, len(pool)):
                m2 = pool[j]
                ov12 = (set(m1["classes"]) & set(m2["classes"])) - {"Com (Rice)", "Rau (Vegetables)", "Canh (Soup)"}
                if ov12:
                    continue
                for k in range(j + 1, len(pool)):
                    m3 = pool[k]
                    ov_k = ((set(m1["classes"]) | set(m2["classes"])) & set(m3["classes"])) - {"Com (Rice)", "Rau (Vegetables)", "Canh (Soup)"}
                    if ov_k:
                        continue
                    sum_k = m1["calories_kcal"] + m2["calories_kcal"] + m3["calories_kcal"]
                    sum_p = m1["protein_g"] + m2["protein_g"] + m3["protein_g"]
                    if sum_k > remaining_kcal or (sum_p - remaining_protein_g) > 10.0:
                        continue
                    under_p = max(0.0, remaining_protein_g - sum_p)
                    over_p = max(0.0, sum_p - remaining_protein_g)
                    kcal_score = 1.4 - abs((sum_k / max(remaining_kcal, 1.0)) - 0.88) * 1.8
                    prot_score = 1.8 - (under_p * 0.05 + over_p * 0.14)
                    sc = kcal_score + prot_score
                    if sc > best_3_score:
                        best_3_score = sc
                        best_3 = (m1, m2, m3)
        if best_3 and (sum(x["protein_g"] for x in best_3) - pair_prot) >= 10.0:
            multi_meal_plan = [
                {k: v for k, v in item.items() if k not in ("tag", "classes")}
                for item in best_3
            ]

    multi_kcal = round(sum(m["calories_kcal"] for m in multi_meal_plan), 1) if multi_meal_plan else 0.0
    multi_prot = round(sum(m["protein_g"] for m in multi_meal_plan), 1) if multi_meal_plan else 0.0
    return {
        "single_options": single_opts,
        "two_meal_plan": two_meal_plan,
        "pair_total_kcal": pair_kcal,
        "pair_total_protein": pair_prot,
        "multi_meal_plan": multi_meal_plan,
        "multi_total_kcal": multi_kcal,
        "multi_total_protein": multi_prot,
        "protein_status": protein_status,
    }


def _dish_name_grams(m: Dict[str, Any]) -> str:
    """Format dish name cleanly with exact component weights if multi-part."""
    name = str(m.get("name", ""))
    detail = str(m.get("components_detail") or "").strip()
    if detail:
        return f"**{name}** ({detail})"
    if re.search(r"\d+\s*g\)", name):
        return f"**{name}**"
    return f"**{name}** ({m['portion_g']}g)"


def _dish_prompt_label(m: Dict[str, Any]) -> str:
    """Plain label with exact ingredient breakdown for LLM prompts."""
    name = str(m.get("name", ""))
    detail = str(m.get("components_detail") or "").strip()
    if detail:
        return f"{name} [{detail}]"
    if re.search(r"\d+\s*g\)", name):
        return name
    return f"{name} ({m['portion_g']}g)"


def plan_full_day_menu(
    target_kcal: float,
    target_protein_g: float,
    goal: str = "maintain",
) -> Dict[str, Any]:
    """Lập thực đơn cả ngày (Bữa sáng, Bữa trưa, Bữa tối + Bữa phụ nếu cần) từ CSDL NIN."""
    pool = _all_meal_candidates(max(target_kcal, 1200.0), goal)
    if not pool:
        return {"meals": [], "total_kcal": 0.0, "total_protein": 0.0, "target_kcal": target_kcal, "target_protein": target_protein_g}

    morning_pool = [m for m in pool if m["tag"] in ("noodle_soup", "rice_plate", "light_protein")]
    lunch_pool = [m for m in pool if m["tag"] in ("high_protein", "balanced", "rice_plate")]
    dinner_pool = [m for m in pool if m["tag"] in ("high_protein", "balanced", "light_protein")]
    snack_pool = [m for m in pool if m["tag"] in ("light", "light_protein", "ultra_light")]

    best_score = -1e9
    best_meals: List[Tuple[str, Dict[str, Any]]] = []

    for m1 in morning_pool:
        for m2 in lunch_pool:
            if m2["name"] == m1["name"]:
                continue
            ov12 = (set(m1["classes"]) & set(m2["classes"])) - {"Com (Rice)", "Rau (Vegetables)", "Canh (Soup)"}
            if ov12:
                continue
            for m3 in dinner_pool:
                if m3["name"] in (m1["name"], m2["name"]):
                    continue
                ov23 = (set(m2["classes"]) & set(m3["classes"])) - {"Com (Rice)", "Rau (Vegetables)", "Canh (Soup)"}
                if ov23:
                    continue
                base_k = m1["calories_kcal"] + m2["calories_kcal"] + m3["calories_kcal"]
                base_p = m1["protein_g"] + m2["protein_g"] + m3["protein_g"]
                if base_k > target_kcal + 120:
                    continue

                candidates_combos: List[Tuple[List[Tuple[str, Dict[str, Any]]], float, float]] = [
                    ([("Bữa sáng", m1), ("Bữa trưa", m2), ("Bữa tối", m3)], base_k, base_p)
                ]
                for sn in snack_pool:
                    if sn["name"] in (m1["name"], m2["name"], m3["name"]):
                        continue
                    sk = base_k + sn["calories_kcal"]
                    sp = base_p + sn["protein_g"]
                    if sk <= target_kcal + 120 and sp <= target_protein_g + 12.0:
                        candidates_combos.append(
                            ([("Bữa sáng", m1), ("Bữa trưa", m2), ("Bữa tối", m3), ("Bữa phụ", sn)], sk, sp)
                        )

                for combo, tot_k, tot_p in candidates_combos:
                    under_k = max(0.0, target_kcal - tot_k)
                    over_k = max(0.0, tot_k - target_kcal)
                    under_p = max(0.0, target_protein_g - tot_p)
                    over_p = max(0.0, tot_p - target_protein_g)
                    if over_p > 12.0:
                        continue
                    kcal_score = 2.0 - (under_k / max(target_kcal, 1.0)) * 2.2 - (over_k / max(target_kcal, 1.0)) * 3.0
                    prot_score = 1.5 - (under_p * 0.025 + over_p * 0.14)
                    variety_bonus = 0.25 if m1["tag"] == "noodle_soup" else 0.0
                    goal_bonus = 0.0
                    if goal == "lose" and sum(x[1]["fat_g"] for x in combo) <= 50.0:
                        goal_bonus += 0.25
                    elif goal == "gain" and tot_p >= target_protein_g * 0.85:
                        goal_bonus += 0.25
                    sc = kcal_score + prot_score + variety_bonus + goal_bonus
                    if sc > best_score:
                        best_score = sc
                        best_meals = combo

    meals_out = [
        (slot, {k: v for k, v in m.items() if k not in ("tag", "classes")})
        for slot, m in best_meals
    ]
    tot_k = round(sum(m["calories_kcal"] for _, m in meals_out), 1)
    tot_p = round(sum(m["protein_g"] for _, m in meals_out), 1)
    return {
        "meals": meals_out,
        "total_kcal": tot_k,
        "total_protein": tot_p,
        "target_kcal": round(target_kcal, 0),
        "target_protein": round(target_protein_g, 1),
    }


def format_full_day_menu_md(
    target_kcal: float,
    target_protein_g: float,
    goal: str = "maintain",
) -> str:
    """Định dạng thực đơn gợi ý cả ngày (3–4 bữa) bám sát mục tiêu calo và protein ngày."""
    day_plan = plan_full_day_menu(target_kcal, target_protein_g, goal=goal)
    meals = day_plan.get("meals") or []
    if not meals:
        return format_remaining_meals_md(target_kcal, target_protein_g, goal=goal, single_limit=3)

    tk, tp = day_plan["total_kcal"], day_plan["total_protein"]
    lines = [
        f"**Thực đơn gợi ý cả ngày từ CSDL NIN** "
        f"*(tổng ≈ {tk:.0f} kcal · {tp:.1f}g Protein so với mục tiêu {target_kcal:.0f} kcal · {target_protein_g:.0f}g Protein)*:"
    ]
    for slot, m in meals:
        lines.append(
            f"- **{slot}:** {_dish_name_grams(m)}: ≈ {m['calories_kcal']} kcal · {m['protein_g']}g Protein"
        )
    spare_k = round(target_kcal - tk, 0)
    if spare_k >= 120:
        lines.append(
            f"\n*Lưu ý: phần năng lượng còn thiếu nhẹ (≈ {spare_k:.0f} kcal) có thể bổ sung thêm 1–2 phần trái cây ít ngọt, sữa chua không đường hoặc thêm nửa chén cơm trong bữa để đạt đủ {target_kcal:.0f} kcal mà không dư đạm.*"
        )
    return "\n".join(lines)


def format_remaining_meals_md(
    remaining_kcal: float,
    remaining_protein_g: float,
    goal: str = "maintain",
    exclude_dishes: Optional[set] = None,
    single_limit: int = 3,
) -> str:
    """Định dạng gợi ý món ăn rõ ràng (có chữ 'Hoặc' giữa các lựa chọn, không cộng dồn gây dư đạm)."""
    plan = plan_remaining_meals(
        remaining_kcal, remaining_protein_g, goal=goal, exclude_dishes=exclude_dishes, limit=single_limit
    )
    opts = plan["single_options"]
    multi_plan = plan.get("multi_meal_plan") or plan.get("two_meal_plan") or []
    parts: List[str] = []

    if remaining_kcal <= 80:
        parts.append(
            "**Gợi ý phần còn lại trong ngày:** Ngân sách calo hôm nay gần chạm ngưỡng — "
            "chỉ nên bổ sung **Rau xanh luộc / Dưa leo** (150g: ≈ 35 kcal · 3g Protein) và nước lọc."
        )
        return "\n".join(parts)

    if plan["protein_status"] == "done":
        alt_lines = "\n".join(
            f"- **{'Hoặc ' if idx > 0 else ''}Lựa chọn {idx + 1}:** {_dish_name_grams(m)}: ≈ {m['calories_kcal']} kcal · {m['protein_g']}g Protein"
            for idx, m in enumerate(opts)
        )
        parts.append(
            f"**Gợi ý bữa nhẹ tiếp theo** *(Protein hôm nay đã gần đủ — chỉ chọn 1 món nhẹ tránh dư đạm)*:\n{alt_lines}\n\n"
            f"*Lưu ý: nếu vẫn thiếu calo có thể thêm trái cây ít ngọt, khoai hoặc rau xanh thay vì ăn thêm nhiều thịt/cá.*"
        )
        return "\n".join(parts)

    if multi_plan:
        n_m = len(multi_plan)
        pk = plan.get("multi_total_kcal", plan.get("pair_total_kcal", 0.0))
        pp = plan.get("multi_total_protein", plan.get("pair_total_protein", 0.0))
        spare_kcal = max(0.0, round(remaining_kcal - pk, 0))
        gap_p = round(remaining_protein_g - pp, 1)
        if abs(gap_p) <= 9.0:
            prot_note = f"khớp mức thiếu {remaining_protein_g:.1f}g, không dư thừa đạm"
            spare_extra = " — không cần nạp thêm thịt/cá để tránh dư Protein."
        elif gap_p > 9.0:
            prot_note = f"đạt {pp:.1f}g / mục tiêu thiếu {remaining_protein_g:.1f}g Protein"
            spare_extra = f" — có thể thêm ≈ {gap_p:.0f}g đạm từ 1–2 quả trứng luộc, 100g ức gà hoặc 1 bìa đậu hũ cho đủ mục tiêu."
        else:
            prot_note = f"đạt {pp:.1f}g (nhỉnh hơn mức thiếu {remaining_protein_g:.1f}g một chút)"
            spare_extra = "."
        slot_names = (
            ["Bữa chính 1 (Trưa)", "Bữa chính 2 (Tối)", "Bữa còn lại (Sáng / Phụ)"]
            if n_m >= 3
            else ["Bữa kế tiếp", "Bữa còn lại"]
        )
        meal_lines = "\n".join(
            f"- **{slot_names[idx]}:** {_dish_name_grams(m)}: ≈ {m['calories_kcal']} kcal · {m['protein_g']}g Protein"
            for idx, m in enumerate(multi_plan[:len(slot_names)])
        )
        extra_note = (
            f"Lưu ý: lượng calo còn lại (≈ {spare_kcal:.0f} kcal) nếu đói có thể bổ sung nhẹ bằng trái cây ít ngọt, cơm/khoai hoặc rau xanh{spare_extra}"
            if spare_kcal >= 140
            else (f"Lưu ý thêm:{spare_extra.lstrip(' —')}" if gap_p > 9.0 else "")
        )
        pair_body = (
            f"**Phương án {n_m} bữa cân đối cho phần còn lại trong ngày** "
            f"*(tổng cộng khoảng {pk:.0f} kcal · {pp:.1f}g Protein, {prot_note})*:\n"
            f"{meal_lines}"
        )
        if extra_note:
            pair_body += f"\n\n*{extra_note}*"
        parts.append(pair_body)

    if opts:
        alt_lines = "\n".join(
            f"- **{'Hoặc ' if idx > 0 else ''}Lựa chọn {idx + 1}:** {_dish_name_grams(m)}: ≈ {m['calories_kcal']} kcal · {m['protein_g']}g Protein"
            for idx, m in enumerate(opts)
        )
        header = (
            "**Hoặc chỉ chọn 1 món đơn lẻ cho bữa tiếp theo** *(mỗi dòng là 1 phương án thay thế cho 1 bữa, không ăn gộp tất cả)*:"
            if multi_plan
            else "**Gợi ý cho bữa còn lại trong ngày** *(chỉ chọn 1 trong các phương án thay thế bên dưới)*:"
        )
        parts.append(f"{header}\n{alt_lines}")

    return "\n\n".join(parts)


def ensure_complete_meal_suggestions(
    reply_text: str,
    remaining_kcal: float,
    remaining_protein_g: float,
    goal: str = "maintain",
    exclude_dishes: Optional[set] = None,
    user_prompt: str = "",
    full_day_mode: bool = False,
) -> str:
    """Bảo đảm phản hồi LLM không bị cắt cụt hay bỏ sót mục 3 (gợi ý món ăn tiếp theo / cả ngày từ CSDL NIN)."""
    import re as _re
    text = (reply_text or "").strip()
    if not text:
        return text
    # Ngăn lỗi parser Markdown GFM hiểu nhầm cặp ký tự '~...~' thành gạch ngang chữ (strikethrough)
    text = _re.sub(r"~(\s*\d)", r"≈ \1".replace("  ", " "), text)

    # Gỡ dấu backtick bị mở dở nếu model bị cắt ngang câu
    if text.count("`") % 2 == 1:
        last_bt = text.rfind("`")
        line_start = text.rfind("\n", 0, last_bt)
        prefix = text[:line_start].rstrip() if line_start != -1 else ""
        if prefix:
            text = prefix + " *(nội dung câu đang dở đã được lược gọn)*"
        else:
            text = text.replace("`", "")

    low_prompt = (user_prompt or "").lower()
    if full_day_mode:
        asks_day_menu = any(
            kw in low_prompt for kw in ("cả ngày", "thực đơn", "mục tiêu", "tăng cơ", "giảm cân", "giữ cân")
        )
        if not asks_day_menu:
            return text
        low_reply = text.lower()
        has_all_slots = all(s in low_reply for s in ("sáng", "trưa", "tối"))
        looks_truncated = not text.rstrip().endswith((".", "!", "?", ")", "*", ":", "”", '"'))
        if has_all_slots and not looks_truncated:
            return text
        day_md = format_full_day_menu_md(remaining_kcal, remaining_protein_g, goal=goal)
        return f"{text.rstrip()}\n\n### Thực đơn gợi ý cả ngày (CSDL NIN)\n{day_md}"

    asks_suggestions = any(
        kw in low_prompt
        for kw in ("gợi ý", "tiếp theo", "thực đơn", "còn lại", "mục tiêu", "ăn gì", "nên ăn")
    )
    if not asks_suggestions:
        return text

    plan = plan_remaining_meals(
        remaining_kcal, remaining_protein_g, goal=goal, exclude_dishes=exclude_dishes, limit=3
    )
    candidate_names = [
        str(m.get("name", "")).split("(")[0].strip().lower()
        for m in (plan.get("two_meal_plan") or []) + (plan.get("single_options") or [])
        if m.get("name")
    ]
    low_reply = text.lower()
    has_section_3 = any(marker in low_reply for marker in ("### 3.", "**3.", "3. gợi ý", "3. đề xuất"))
    has_candidate = any(name and name in low_reply for name in candidate_names)
    looks_truncated = not text.rstrip().endswith((".", "!", "?", ")", "*", ":", "”", '"'))

    if has_section_3 and has_candidate and not looks_truncated:
        return text

    if has_candidate and not looks_truncated and ("hoặc" in low_reply or "bữa kế tiếp" in low_reply):
        return text

    sug_md = format_remaining_meals_md(
        remaining_kcal, remaining_protein_g, goal=goal, exclude_dishes=exclude_dishes, single_limit=3
    )
    if not sug_md:
        return text
    return f"{text.rstrip()}\n\n### 3. Gợi ý các món tiếp theo trong ngày (CSDL NIN)\n{sug_md}"


def get_llm_advisory_contract() -> str:
    """
    Returns the strict system prompt defining the LLM's role contract.
    Strictly decouples narrative explanation from deterministic calculations.
    """
    return (
        "Bạn là chuyên gia tư vấn dinh dưỡng ẩm thực Việt Nam.\n\n"
        "KIẾN TRÚC PHÂN TÁCH:\n"
        "Toàn bộ số liệu dinh dưỡng, tỷ lệ khuyến nghị, phép trừ calo còn lại và danh sách thực đơn gợi ý "
        "từ CSDL Viện Dinh dưỡng Quốc gia (NIN) đã được tính toán xác định trước bằng Python Rule Engine.\n\n"
        "TRÁCH NHIỆM CỦA BẠN - TRẢ LỜI NGẮN GỌN ĐÚNG 3 PHẦN:\n"
        "1. Đánh giá bữa vừa ăn: Nêu rõ tên món, khối lượng thực tế và con số calo (energy_kcal). Nhận xét ngắn gọn 1 câu về cân bằng dinh dưỡng.\n"
        "2. Ngân sách calo còn lại: Trình bày đúng phép trừ daily_target_kcal - consumed_kcal = remaining_kcal (và remaining_protein_g) cho các bữa còn lại.\n"
        "3. Gợi ý thực đơn bữa tiếp theo: CHỈ ĐƯỢC CHỌN món trong 'next_meal_suggestions', trình bày rõ dưới dạng lựa chọn thay thế (có chữ 'Hoặc') hoặc 2 bữa cộng lại KHÔNG vượt quá remaining_protein_g + 8g để tránh dư thừa đạm; giữ nguyên tên món, khối lượng (g), calo (kcal) và protein (g).\n\n"
        "GIỚI HẠN BẮT BUỘC:\n"
        "- TUYỆT ĐỐI KHÔNG tự bịa tên món ăn ngoài 'next_meal_suggestions'.\n"
        "- KHÔNG tự tính toán lại hoặc sửa đổi các con số trong remaining_daily_budget và next_meal_suggestions.\n"
        "- Trả lời súc tích dưới 180 từ, định dạng Markdown rõ ràng.\n"
        "- LƯU Ý Y TẾ: Số liệu mang tính tham khảo dinh dưỡng. Khi hỏi về bệnh lý, khuyên người dùng tham khảo bác sĩ."
    )
