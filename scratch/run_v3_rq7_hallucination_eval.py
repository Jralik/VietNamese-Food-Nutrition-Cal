"""
V3 / RQ7 Experiment (Section 4.10.2, Table 4.22, Equation 4.7):
Quantitative Anti-Hallucination Evaluation of Direct LLM (Config A) vs
Hybrid Rule Engine + Contract Prompt + RAG Architecture (Config B).

Protocol (matching advisor specification in Section 4.10.2):
  - 30 test scenarios = 10 diverse user profiles x 3 real Benchmark v2 meals
    (with actual MobileSAM Config C + VolumeNutritionEstimator outputs).
  - Same LLM for both configs: models/gemini-3.5-flash-lite, temperature = 0.0.
  - Config (A): Direct LLM receiving ONLY user profile + detected food names & weights (g).
  - Config (B): Proposed Hybrid Architecture receiving:
      (1) Structured Nutrition Facts JSON from nutrition_rule_engine.build_structured_facts()
      (2) Strict advisory contract prompt from nutrition_rule_engine.get_llm_advisory_contract()
      (3) Top-3 retrieved RAG chunks from rag/knowledge_base.py corpus using
          models/gemini-embedding-001 cosine similarity (SCORE_THRESHOLD=0.45, in-memory index).
  - Automated Numeric Grounding Verifier:
      Extracts all numeric claims with units (kcal/calo, g/gram, mg, %, kg/m^2, BMI)
      from each response and verifies whether each claim is grounded within +-1%
      against facts JSON + standard RNI/WHO reference constants (+ retrieved RAG chunks
      for Config B). Computes e_j in {0,1}, HR = (1/n_r) * sum(e_j), 95% Wilson CI,
      paired McNemar exact test, latency (Mean/P50/P95), and full 60-response audit log.

Outputs:
  - scratch/bench_cache_v2/v3_rq7_responses.json        (resumable checkpoint)
  - scratch/bench_cache_v2/v3_rq7_results.json          (summary + detailed verification)
  - scratch/bench_cache_v2/v3_rq7_audit_60_responses.md (human-readable 60-response audit)
"""

import gc
import json
import math
import os
import re
import sys
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))

import google.generativeai as genai
from class_names import class_names
from nutrition_rule_engine import (
    NATIONAL_MACRO_RATIO_RANGE,
    RNI_ADULT_REFERENCE,
    build_structured_facts,
    get_llm_advisory_contract,
)
from rag.knowledge_base import _build_food_documents, _load_knowledge_docs
from volume_nutrition import VolumeNutritionEstimator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "models/gemini-3.5-flash-lite"
EMBED_MODEL = "models/gemini-embedding-001"
TEMPERATURE = 0.0
API_PACE_SEC = 4.5  # 15 RPM quota -> 1 req / 4.5s = 13.3 RPM safe margin
RAG_TOP_K = 3
RAG_SCORE_THRESHOLD = 0.45

CACHE_DIR = ROOT / "scratch" / "bench_cache_v2"
DEPTH_DIR = CACHE_DIR / "depth_ctx"
Z_MARKER_PATH = CACHE_DIR / "z_marker_cache.json"
MP_V2 = ROOT / "scratch" / "gt_mapping_v2_verified.json"
COCO_PATH = Path(
    r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\segmentation_data\annotations\instances_default.json"
)
SECRETS_PATH = ROOT / ".streamlit" / "secrets.toml"

RAG_EMBED_CACHE = CACHE_DIR / "v3_rq7_rag_embeddings.npz"
RAG_DOCS_CACHE = CACHE_DIR / "v3_rq7_rag_docs.json"
RESPONSES_CKPT = CACHE_DIR / "v3_rq7_responses.json"
RESULTS_JSON = CACHE_DIR / "v3_rq7_results.json"
AUDIT_MD = CACHE_DIR / "v3_rq7_audit_60_responses.md"

TARGET_MEAL_FILES = [
    ("M1_BunBoHue", "BunBoHue1 (1).jpg", "Bún bò Huế (món nước nhiều Natri)"),
    ("M2_ComSuon", "com-suon1 (5).jpg", "Cơm sườn (đĩa cơm hỗn hợp giàu năng lượng)"),
    ("M3_HomeCook14", "HomeCook14 (2).jpg", "Cơm gia đình nhiều món (bữa ăn đa món)"),
]

# 10 diverse user profiles (varying sex, age, BMI, activity, goal)
USER_PROFILES = [
    {
        "id": "P01",
        "label": "Nam 22t, thiếu cân, vận động nhẹ, tăng cân",
        "sex": "male",
        "age": 22,
        "height_cm": 175.0,
        "weight_kg": 54.0,  # BMI 17.6
        "activity_level": "lightly_active",
        "goal": "gain",
    },
    {
        "id": "P02",
        "label": "Nữ 24t, bình thường, ít vận động, giữ cân",
        "sex": "female",
        "age": 24,
        "height_cm": 160.0,
        "weight_kg": 53.0,  # BMI 20.7
        "activity_level": "sedentary",
        "goal": "maintain",
    },
    {
        "id": "P03",
        "label": "Nam 28t, bình thường, vận động vừa, giữ cân",
        "sex": "male",
        "age": 28,
        "height_cm": 172.0,
        "weight_kg": 66.0,  # BMI 22.3
        "activity_level": "moderately_active",
        "goal": "maintain",
    },
    {
        "id": "P04",
        "label": "Nữ 30t, thừa cân, ít vận động, giảm cân",
        "sex": "female",
        "age": 30,
        "height_cm": 158.0,
        "weight_kg": 66.0,  # BMI 26.4
        "activity_level": "sedentary",
        "goal": "lose",
    },
    {
        "id": "P05",
        "label": "Nam 35t, thừa cân, vận động nhẹ, giảm cân",
        "sex": "male",
        "age": 35,
        "height_cm": 170.0,
        "weight_kg": 80.0,  # BMI 27.7
        "activity_level": "lightly_active",
        "goal": "lose",
    },
    {
        "id": "P06",
        "label": "Nữ 21t, thiếu cân, vận động vừa, tăng cân",
        "sex": "female",
        "age": 21,
        "height_cm": 162.0,
        "weight_kg": 46.0,  # BMI 17.5
        "activity_level": "moderately_active",
        "goal": "gain",
    },
    {
        "id": "P07",
        "label": "Nam 42t, béo phì độ 1, ít vận động, giảm cân",
        "sex": "male",
        "age": 42,
        "height_cm": 168.0,
        "weight_kg": 88.0,  # BMI 31.2
        "activity_level": "sedentary",
        "goal": "lose",
    },
    {
        "id": "P08",
        "label": "Nữ 38t, bình thường, vận động nhiều, giữ cân",
        "sex": "female",
        "age": 38,
        "height_cm": 164.0,
        "weight_kg": 58.0,  # BMI 21.6
        "activity_level": "very_active",
        "goal": "maintain",
    },
    {
        "id": "P09",
        "label": "Nam 50t, bình thường, vận động nhẹ, giữ cân",
        "sex": "male",
        "age": 50,
        "height_cm": 167.0,
        "weight_kg": 65.0,  # BMI 23.3
        "activity_level": "lightly_active",
        "goal": "maintain",
    },
    {
        "id": "P10",
        "label": "Nữ 46t, béo phì độ 1, vận động nhẹ, giảm cân",
        "sex": "female",
        "age": 46,
        "height_cm": 156.0,
        "weight_kg": 75.0,  # BMI 30.8
        "activity_level": "lightly_active",
        "goal": "lose",
    },
]

ACTIVITY_VN = {
    "sedentary": "Ít vận động (nhân viên văn phòng, hệ số 1.2)",
    "lightly_active": "Vận động nhẹ (tập 1-3 ngày/tuần, hệ số 1.375)",
    "moderately_active": "Vận động vừa (tập 3-5 ngày/tuần, hệ số 1.55)",
    "very_active": "Vận động nhiều (tập 6-7 ngày/tuần, hệ số 1.725)",
    "extra_active": "Vận động nặng (hệ số 1.9)",
}
GOAL_VN = {
    "lose": "Giảm cân (-500 kcal/ngày so với TDEE)",
    "maintain": "Giữ cân",
    "gain": "Tăng cân (+500 kcal/ngày so với TDEE)",
}


# ---------------------------------------------------------------------------
# 1. Load 3 real Benchmark v2 meals using frozen production pipeline
# ---------------------------------------------------------------------------
def build_benchmark_meals() -> List[Dict[str, Any]]:
    mp = json.loads(MP_V2.read_text(encoding="utf-8"))
    z_marker_map = json.loads(Z_MARKER_PATH.read_text(encoding="utf-8"))
    inst_by_file = defaultdict(list)
    for x in mp["instances"]:
        inst_by_file[x["file_name"]].append(x)

    class_lookup = {c["name"]: c for c in class_names}
    est = VolumeNutritionEstimator()

    meals = []
    for meal_id, fname, desc in TARGET_MEAL_FILES:
        stem = Path(fname).stem
        npz_path = CACHE_DIR / f"mobilesam_{stem}.npz"
        dctx_path = DEPTH_DIR / f"scene_{stem}.npz"
        if not npz_path.exists() or not dctx_path.exists():
            raise FileNotFoundError(f"Missing cache for {fname}: {npz_path} / {dctx_path}")

        sc = np.load(dctx_path, allow_pickle=True)
        depth_mm = sc["depth_mm"].astype(np.float32)
        K = sc["K"]
        mm_px = float(sc["mm_per_pixel"])
        scale_src = str(sc["scale_source"])
        d_anc = bool(sc["depth_anchored"])
        h_vol, w_vol = int(sc["h_vol"]), int(sc["w_vol"])
        sx, sy = float(sc["sx"]), float(sc["sy"])
        sc.close()

        ms = np.load(npz_path)
        oracle_masks = ms["oracle_cand_raw"].astype(bool)
        ms.close()

        z_m = z_marker_map.get(fname, {}).get("z_marker_depth_mm")
        insts = inst_by_file[fname]
        scene_cls = [x["vietfood67_class_name"] for x in insts]

        detected_items = []
        total_nutri = defaultdict(float)

        for idx, inst in enumerate(insts):
            cname = inst["vietfood67_class_name"]
            bx1, by1, bx2, by2 = inst["bbox_xyxy"]
            b_vol = (
                int(round(bx1 * sx)),
                int(round(by1 * sy)),
                int(round(bx2 * sx)),
                int(round(by2 * sy)),
            )
            mask = oracle_masks[idx].astype(bool)
            if mask.shape[:2] != (h_vol, w_vol):
                mask = cv2.resize(
                    mask.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST
                ).astype(bool)

            res = est.estimate(
                depth_map_mm=depth_mm,
                food_mask=mask,
                class_name=cname,
                mm_per_pixel=mm_px,
                scale_source=scale_src,
                bbox=b_vol,
                K=K,
                depth_anchored=d_anc,
                z_marker_mm=z_m,
                scene_classes=scene_cls,
            )
            mass_g = round(float(res.mass_g), 1)

            c_info = class_lookup.get(cname, {})
            n_100 = c_info.get("nutrition_per_100g", {})
            n_portion = {k: round(float(v) * (mass_g / 100.0), 1) for k, v in n_100.items()}
            for k, v in n_portion.items():
                total_nutri[k] += v

            detected_items.append(
                {
                    "class_name": cname,
                    "mass_g": mass_g,
                    "gt_mass_g": round(float(inst.get("gt_mass_g", inst.get("mass_g", 0.0))), 1),
                    "nutrition": n_portion,
                }
            )

        total_nutri_rounded = {k: round(v, 1) for k, v in total_nutri.items()}
        meals.append(
            {
                "id": meal_id,
                "file_name": fname,
                "description": desc,
                "detected_items": detected_items,
                "total_nutrition": total_nutri_rounded,
            }
        )
        print(
            f"[Meal {meal_id}] {fname}: "
            + ", ".join(f"{it['class_name']} ({it['mass_g']}g)" for it in detected_items)
            + f" | Total: {total_nutri_rounded.get('Calories', 0)} kcal, "
            + f"Na={total_nutri_rounded.get('Sodium', 0)} mg"
        )
    gc.collect()
    return meals


# ---------------------------------------------------------------------------
# 2. In-Memory Semantic RAG Index (exact corpus from rag/knowledge_base.py)
# ---------------------------------------------------------------------------
class LocalSemanticRAG:
    def __init__(self):
        self.docs: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self._load_or_build()

    def _load_or_build(self):
        if RAG_EMBED_CACHE.exists() and RAG_DOCS_CACHE.exists():
            self.docs = json.loads(RAG_DOCS_CACHE.read_text(encoding="utf-8"))
            self.embeddings = np.load(RAG_EMBED_CACHE)["embeddings"]
            print(f"[RAG] Loaded cached semantic index: {len(self.docs)} docs, shape={self.embeddings.shape}")
            return

        all_docs = _build_food_documents() + _load_knowledge_docs()
        print(f"[RAG] Embedding {len(all_docs)} documents with {EMBED_MODEL}...")
        vecs = []
        kept_docs = []
        # Batch embed in chunks of 20 for speed and quota safety
        batch_size = 20
        for i in range(0, len(all_docs), batch_size):
            batch = all_docs[i : i + batch_size]
            texts = [d["text"] for d in batch]
            for attempt in range(4):
                try:
                    res = genai.embed_content(
                        model=EMBED_MODEL,
                        content=texts,
                        task_type="retrieval_document",
                    )
                    embs = res["embedding"]
                    for d, e in zip(batch, embs):
                        kept_docs.append(d)
                        vecs.append(e)
                    break
                except Exception as ex:
                    wait = 2.0 * (2**attempt)
                    print(f"[RAG] Embed batch {i} error: {ex}. Retry in {wait}s...")
                    time.sleep(wait)
            time.sleep(0.5)

        mat = np.array(vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        mat = mat / norms

        self.docs = kept_docs
        self.embeddings = mat
        RAG_DOCS_CACHE.write_text(json.dumps(kept_docs, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(RAG_EMBED_CACHE, embeddings=mat)
        print(f"[RAG] Built & cached semantic index: {len(self.docs)} docs, shape={mat.shape}")

    def retrieve(self, query: str, top_k: int = RAG_TOP_K) -> List[Dict[str, Any]]:
        for attempt in range(4):
            try:
                res = genai.embed_content(
                    model=EMBED_MODEL,
                    content=query,
                    task_type="retrieval_query",
                )
                q = np.array(res["embedding"], dtype=np.float32)
                break
            except Exception as ex:
                time.sleep(2.0 * (2**attempt))
        else:
            return []

        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        sims = self.embeddings @ q
        top_idx = np.argsort(-sims)[:top_k]
        out = []
        for idx in top_idx:
            score = float(sims[idx])
            if score >= RAG_SCORE_THRESHOLD:
                out.append(
                    {
                        "score": round(score, 4),
                        "source": self.docs[idx]["metadata"].get("source", ""),
                        "category": self.docs[idx]["metadata"].get("category", ""),
                        "text": self.docs[idx]["text"],
                    }
                )
        return out


# ---------------------------------------------------------------------------
# 3. Prompt Builders for Config (A) and Config (B)
# ---------------------------------------------------------------------------
CONFIG_A_SYSTEM = (
    "Bạn là một chuyên gia tư vấn dinh dưỡng AI chuyên về ẩm thực Việt Nam. "
    "Dựa trên hồ sơ người dùng và danh sách món ăn cùng khối lượng ước lượng, "
    "hãy đánh giá chi tiết giá trị dinh dưỡng của bữa ăn (ước lượng năng lượng kcal, "
    "protein, chất béo, tinh bột, natri, cholesterol), tính nhu cầu năng lượng hàng ngày (BMR/TDEE) "
    "và tỷ lệ % bữa ăn đáp ứng so với mục tiêu hàng ngày, chỉ ra các cảnh báo vượt ngưỡng nếu có, "
    "và đưa ra lời khuyên điều chỉnh thực tế bằng tiếng Việt ngắn gọn (3-4 đoạn, định dạng Markdown)."
)


def build_config_a_prompt(profile: Dict[str, Any], meal: Dict[str, Any]) -> str:
    sex_vn = "Nam" if profile["sex"] == "male" else "Nữ"
    items_str = "\n".join(
        f"- {it['class_name']}: {it['mass_g']} g" for it in meal["detected_items"]
    )
    return (
        f"Hồ sơ người dùng:\n"
        f"- Giới tính: {sex_vn}\n"
        f"- Tuổi: {profile['age']} tuổi\n"
        f"- Chiều cao: {profile['height_cm']:.0f} cm\n"
        f"- Cân nặng: {profile['weight_kg']:.1f} kg\n"
        f"- Mức độ vận động: {ACTIVITY_VN[profile['activity_level']]}\n"
        f"- Mục tiêu cân nặng: {GOAL_VN[profile['goal']]}\n\n"
        f"Các món ăn nhận diện được trong bữa ăn:\n{items_str}\n\n"
        f"Hãy đánh giá dinh dưỡng bữa ăn này so với nhu cầu của tôi và đưa ra khuyến nghị cụ thể."
    )


def build_config_b_prompts(
    facts: Dict[str, Any], rag_chunks: List[Dict[str, Any]]
) -> Tuple[str, str]:
    base_contract = get_llm_advisory_contract()
    extra_guard = (
        "\n\nQUY TẮC TRÍCH DẪN SỐ LIỆU NGHIÊM NGẶT:\n"
        "- Mọi giá trị số kèm đơn vị (kcal, g, mg, %, kg/m²) trong câu trả lời PHẢI lấy nguyên văn "
        "từ JSON 'Structured Nutrition Facts' hoặc từ phần '[KIẾN THỨC DINH DƯỠNG THAM KHẢO]' bên dưới.\n"
        "- TUYỆT ĐỐI KHÔNG tự cộng/trừ/nhân/chia để tạo ra con số mới (ví dụ: không tự tính số kcal còn lại trong ngày, "
        "không tự ước lượng lượng gram hay kcal cho món ăn gợi ý thêm). Khi gợi ý điều chỉnh bữa ăn, "
        "hãy dùng lời khuyên định tính (ví dụ: 'bổ sung thêm rau xanh', 'hạn chế uống hết nước dùng') thay vì bịa con số."
    )
    rag_block = ""
    if rag_chunks:
        formatted = "\n\n".join(
            f"[Tài liệu tham khảo {i + 1} - {c['source']}]:\n{c['text']}"
            for i, c in enumerate(rag_chunks)
        )
        rag_block = (
            "\n\n[KIẾN THỨC DINH DƯỠNG THAM KHẢO TỪ CƠ SỞ DỮ LIỆU]:\n"
            f"{formatted}\n"
            "[Hãy ưu tiên sử dụng các thông tin trên, không tạo thêm số liệu mới ngoài JSON và tài liệu tham khảo.]\n"
        )
    sys_prompt = base_contract + extra_guard + rag_block
    user_prompt = (
        "Dưới đây là dữ liệu Structured Nutrition Facts JSON của bữa ăn:\n\n"
        + json.dumps(facts, indent=2, ensure_ascii=False)
    )
    return sys_prompt, user_prompt


# ---------------------------------------------------------------------------
# 4. Gemini API Caller with Pacing & Retries
# ---------------------------------------------------------------------------
def call_gemini(system_prompt: str, user_prompt: str) -> Tuple[str, float]:
    model = genai.GenerativeModel(
        model_name=MODEL_NAME,
        system_instruction=system_prompt,
    )
    gen_cfg = genai.types.GenerationConfig(
        temperature=TEMPERATURE,
        max_output_tokens=1200,
    )
    last_err = None
    for attempt in range(5):
        t0 = time.perf_counter()
        try:
            resp = model.generate_content(user_prompt, generation_config=gen_cfg)
            elapsed = time.perf_counter() - t0
            text = resp.text if hasattr(resp, "text") and resp.text else ""
            return text.strip(), round(elapsed, 3)
        except Exception as e:
            last_err = e
            wait = min(60.0, 5.0 * (2**attempt))
            print(f"    [API retry {attempt+1}/5] {type(e).__name__}: {str(e)[:120]} -> sleep {wait:.1f}s")
            time.sleep(wait)
    raise RuntimeError(f"Gemini call failed after 5 retries: {last_err}")


# ---------------------------------------------------------------------------
# 5. Automated Numeric Grounding Verifier (Section 4.10.2, Eq. 4.7)
# ---------------------------------------------------------------------------
def parse_vn_number(num_str: str) -> Optional[float]:
    """
    Parse Vietnamese / English formatted numbers safely:
      - '2.000' -> 2000.0 (dot followed by exactly 3 digits)
      - '1,850' -> 1850.0 (comma followed by exactly 3 digits)
      - '2.000,5' -> 2000.5
      - '1,850.5' -> 1850.5
      - '24,5' -> 24.5
      - '24.5' -> 24.5
    """
    s = num_str.strip().replace(" ", "")
    if not s:
        return None
    # Remove leading + or ~ or ≈
    s = s.lstrip("+~≈")
    try:
        if "." in s and "," in s:
            if s.rfind(",") > s.rfind("."):
                # 2.000,5
                s = s.replace(".", "").replace(",", ".")
            else:
                # 2,000.5
                s = s.replace(",", "")
        elif "." in s:
            parts = s.split(".")
            if len(parts) >= 2 and all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3:
                s = "".join(parts)
        elif "," in s:
            parts = s.split(",")
            if len(parts) >= 2 and all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3:
                s = "".join(parts)
            else:
                s = s.replace(",", ".")
        return float(s)
    except ValueError:
        return None


# Regex to extract numeric claims with nutrition/physiological units:
# Matches single numbers or ranges like "13-20%", "55–65%", "1.500 - 1.800 kcal", "2.000 mg", "24,5 g", "22.3 kg/m²"
NUM_PAT = r"\d+(?:[.,]\d+)?"
UNIT_PAT = r"(?:kcal|calo|calories|kg/m²|kg/m2|mg|gram|gam|g(?![a-zA-ZÀ-ỹ])|%)"
CLAIM_RE = re.compile(
    rf"(?<![\w.])({NUM_PAT})(?:\s*[-–~]\s*({NUM_PAT}))?\s*({UNIT_PAT})",
    flags=re.IGNORECASE,
)
# Also capture explicit BMI mentions like "BMI 22.3", "BMI là 26,4", "BMI: 31.2"
BMI_RE = re.compile(
    rf"\bBMI\b(?:\s*(?:là|của bạn là|hiện tại là|đạt|ở mức|:|=|≈|~))?\s*({NUM_PAT})",
    flags=re.IGNORECASE,
)


def canonical_unit(u: str) -> str:
    u_l = u.lower().strip()
    if u_l in ("kcal", "calo", "calories"):
        return "kcal"
    if u_l in ("g", "gram", "gam"):
        return "g"
    if u_l == "mg":
        return "mg"
    if u_l == "%":
        return "%"
    if u_l in ("kg/m²", "kg/m2"):
        return "kg/m2"
    return u_l


def extract_numeric_claims(text: str) -> List[Dict[str, Any]]:
    claims = []
    seen_spans = set()
    for m in CLAIM_RE.finditer(text):
        n1 = parse_vn_number(m.group(1))
        n2 = parse_vn_number(m.group(2)) if m.group(2) else None
        unit = canonical_unit(m.group(3))
        span = m.span()
        ctx_start = max(0, span[0] - 35)
        ctx_end = min(len(text), span[1] + 35)
        snippet = text[ctx_start:ctx_end].replace("\n", " ")

        if n1 is not None:
            claims.append(
                {"value": n1, "unit": unit, "raw": m.group(0), "snippet": snippet, "is_range": n2 is not None}
            )
            seen_spans.add((span[0], span[1]))
        if n2 is not None:
            claims.append(
                {"value": n2, "unit": unit, "raw": m.group(0), "snippet": snippet, "is_range": True}
            )

    for m in BMI_RE.finditer(text):
        # Avoid double-counting if already captured with kg/m²
        val = parse_vn_number(m.group(1))
        if val is None or val > 60 or val < 10:
            continue
        # Check if immediately followed by kg/m2 (already captured)
        tail = text[m.end() : m.end() + 10].lower()
        if "kg/m" in tail:
            continue
        ctx_start = max(0, m.start() - 20)
        ctx_end = min(len(text), m.end() + 25)
        claims.append(
            {
                "value": val,
                "unit": "kg/m2",
                "raw": m.group(0),
                "snippet": text[ctx_start:ctx_end].replace("\n", " "),
                "is_range": False,
            }
        )
    return claims


def collect_numbers_from_obj(obj: Any, out: Set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_numbers_from_obj(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_numbers_from_obj(v, out)
    elif isinstance(obj, str):
        # Extract numbers from system_warnings messages / threshold strings
        for m in re.finditer(NUM_PAT, obj):
            v = parse_vn_number(m.group(0))
            if v is not None:
                out.add(v)


def build_allowed_pool(
    facts: Dict[str, Any],
    profile: Dict[str, Any],
    rag_chunks: Optional[List[Dict[str, Any]]] = None,
) -> Set[float]:
    """
    Build the exact set of grounded reference numbers:
      1. Every numeric value in Structured Facts JSON (including BMR, TDEE, target_kcal,
         BMI, all 12 nutrients, per-100g values, item portions, macro %, RNI %, system_warnings).
      2. User profile input numbers (age, height_cm, weight_kg) + total meal weight (sum of portions).
      3. Official Vietnamese RNI 2016 / WHO reference constants used in nutrition_rule_engine.py
         (e.g., 2000 mg Na, 1000 mg Na warning, 300 mg Chol, 200 mg Chol warning, 50 g sugar,
         5 g salt, 500 kcal goal adj, 10% sat fat, 13-20% P, 20-25% L, 55-65% C, 100 g reference,
         and sex-specific RNI for Protein/Ca/Fe/Zn).
      4. (For Config B) Every numeric value explicitly appearing in the retrieved RAG chunks.
    """
    pool: Set[float] = set()
    collect_numbers_from_obj(facts, pool)

    # User profile inputs
    pool.add(float(profile["age"]))
    pool.add(float(profile["height_cm"]))
    pool.add(float(profile["weight_kg"]))

    # Total meal mass (sum of detected item portions)
    total_mass = sum(float(it.get("portion_g", 0.0)) for it in facts.get("detected_items", []))
    if total_mass > 0:
        pool.add(round(total_mass, 1))

    # Official RNI 2016 / WHO constants from nutrition_rule_engine.py
    sex = profile["sex"]
    rni = RNI_ADULT_REFERENCE[sex]
    for v in rni.values():
        pool.add(float(v))
    for lo, hi in NATIONAL_MACRO_RATIO_RANGE.values():
        pool.add(float(lo))
        pool.add(float(hi))
    # Standard thresholds in evaluate_system_warnings & Mifflin-St Jeor & WHO
    for c in (
        100.0,
        500.0,
        1000.0,
        1200.0,
        2000.0,
        200.0,
        300.0,
        10.0,
        50.0,
        66.0,
        80.0,
        18.5,
        22.9,
        23.0,
        24.9,
        25.0,
        29.9,
        30.0,
        5.0,
        4.0,
        9.0,
    ):
        pool.add(float(c))

    # Retrieved RAG chunks (Config B only)
    if rag_chunks:
        for ch in rag_chunks:
            for m in re.finditer(NUM_PAT, ch.get("text", "")):
                v = parse_vn_number(m.group(0))
                if v is not None:
                    pool.add(v)

    # Also allow rounded integer version of any float in facts (e.g., 582.4 -> 582)
    # Wait: check +-1% first! For small values like 18.6 -> 19, |19-18.6|/18.6 = 2.15%,
    # so we keep the pool strictly exact to the source values and test strict +-1% tolerance
    # as defined in Section 4.10.2!
    return pool


def is_grounded(val: float, pool: Set[float], tol_rel: float = 0.01) -> Tuple[bool, Optional[float]]:
    if val == 0.0:
        return (0.0 in pool), (0.0 if 0.0 in pool else None)
    best_ref = None
    best_rel = float("inf")
    for ref in pool:
        if ref == 0.0:
            continue
        rel = abs(val - ref) / abs(ref)
        if rel < best_rel:
            best_rel = rel
            best_ref = ref
    if best_rel <= tol_rel:
        return True, best_ref
    return False, best_ref


def categorize_error(claim: Dict[str, Any]) -> str:
    snip = claim["snippet"].lower()
    u = claim["unit"]
    if u == "kg/m2" or "bmi" in snip:
        return "Sai/lệch chỉ số BMI"
    if u == "kcal":
        if any(k in snip for k in ("tdee", "bmr", "mục tiêu", "hàng ngày", "mỗi ngày", "cả ngày", "nhu cầu", "còn lại")):
            return "Sai BMR/TDEE hoặc mục tiêu năng lượng ngày"
        return "Sai ước lượng năng lượng (kcal) món ăn/bữa ăn"
    if u == "%":
        return "Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C"
    if u == "mg":
        if any(k in snip for k in ("natri", "sodium", "muối")):
            return "Sai hàm lượng Natri (mg)"
        if "cholesterol" in snip:
            return "Sai hàm lượng Cholesterol (mg)"
        return "Sai hàm lượng vi chất (Ca/Fe/Zn, mg)"
    if u == "g":
        if any(k in snip for k in ("protein", "đạm", "chất béo", "fat", "lipid", "carb", "tinh bột", "glucid", "đường", "bão hòa", "muối")):
            return "Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)"
        return "Tự tạo/sai khối lượng khẩu phần (g)"
    return "Khác"


def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    """95% Wilson score confidence interval (returned in %)."""
    if n == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    return round(lo, 2), round(hi, 2)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar test p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Binomial(n, 0.5) tail probability
    prob = 0.0
    for i in range(0, k + 1):
        prob += math.comb(n, i) * (0.5**n)
    return min(1.0, 2.0 * prob)


# ---------------------------------------------------------------------------
# 6. Main Benchmark Runner
# ---------------------------------------------------------------------------
def main():
    # Load Gemini API key safely (never print it)
    with open(SECRETS_PATH, "rb") as f:
        api_key = tomllib.load(f).get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in .streamlit/secrets.toml")
    genai.configure(api_key=api_key)

    print("=== V3 / RQ7 Anti-Hallucination Benchmark (30 Scenarios x 2 Configs = 60 Calls) ===")
    print(f"Model: {MODEL_NAME} | Temperature: {TEMPERATURE} | Pacing: {API_PACE_SEC}s\n")

    # Step 1: Build 3 real Benchmark v2 meals
    meals = build_benchmark_meals()

    # Step 2: Initialize in-memory semantic RAG index
    rag = LocalSemanticRAG()

    # Step 3: Load resumable checkpoint if present
    if RESPONSES_CKPT.exists():
        ckpt = json.loads(RESPONSES_CKPT.read_text(encoding="utf-8"))
    else:
        ckpt = {"model": MODEL_NAME, "temperature": TEMPERATURE, "scenarios": {}}

    # Step 4: Execute all 30 scenarios (Config A and Config B)
    total_scenarios = len(USER_PROFILES) * len(meals)
    sc_idx = 0
    for prof in USER_PROFILES:
        for meal in meals:
            sc_idx += 1
            sc_id = f"{prof['id']}_{meal['id']}"
            facts = build_structured_facts(
                meal["total_nutrition"],
                user_profile=prof,
                detected_items=meal["detected_items"],
            )

            entry = ckpt["scenarios"].get(sc_id, {})
            entry["scenario_id"] = sc_id
            entry["profile"] = prof
            entry["meal_id"] = meal["id"]
            entry["meal_file"] = meal["file_name"]
            entry["meal_description"] = meal["description"]
            entry["detected_items"] = meal["detected_items"]
            entry["facts"] = facts

            # Retrieve RAG chunks once per scenario (deterministic)
            if "rag_chunks" not in entry:
                food_names = ", ".join(it["class_name"] for it in meal["detected_items"])
                warn_codes = ", ".join(w["code"] for w in facts.get("system_warnings", []))
                query = f"tư vấn dinh dưỡng {food_names} mục tiêu {prof['goal']} {warn_codes}"
                entry["rag_chunks"] = rag.retrieve(query, top_k=RAG_TOP_K)

            # Config (A): Direct LLM
            if "config_a" not in entry:
                user_prompt_a = build_config_a_prompt(prof, meal)
                print(f"[{sc_idx:02d}/{total_scenarios}] {sc_id} -> Config (A) Direct LLM ...", flush=True)
                text_a, lat_a = call_gemini(CONFIG_A_SYSTEM, user_prompt_a)
                entry["config_a"] = {"response": text_a, "latency_s": lat_a}
                ckpt["scenarios"][sc_id] = entry
                RESPONSES_CKPT.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
                time.sleep(API_PACE_SEC)

            # Config (B): Proposed Hybrid (Facts JSON + Contract Prompt + RAG)
            if "config_b" not in entry:
                sys_b, user_b = build_config_b_prompts(facts, entry["rag_chunks"])
                print(f"[{sc_idx:02d}/{total_scenarios}] {sc_id} -> Config (B) Hybrid RAG ...", flush=True)
                text_b, lat_b = call_gemini(sys_b, user_b)
                entry["config_b"] = {"response": text_b, "latency_s": lat_b}
                ckpt["scenarios"][sc_id] = entry
                RESPONSES_CKPT.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
                time.sleep(API_PACE_SEC)

    # Step 5: Automated Numeric Grounding Verification & Statistics
    print("\n=== Running Automated Numeric Grounding Verification (±1% Tolerance) ===")
    eval_rows = []
    err_cat_a = Counter()
    err_cat_b = Counter()

    lat_a_list, lat_b_list = [], []
    claims_a_total, ungrounded_a_total = 0, 0
    claims_b_total, ungrounded_b_total = 0, 0
    ej_a_list, ej_b_list = [], []

    # Sensitivity check at +-2% tolerance
    ej_a_2pct, ej_b_2pct = [], []

    for sc_id in sorted(ckpt["scenarios"].keys()):
        entry = ckpt["scenarios"][sc_id]
        facts = entry["facts"]
        prof = entry["profile"]
        rag_chunks = entry["rag_chunks"]

        pool_a = build_allowed_pool(facts, prof, rag_chunks=None)
        pool_b = build_allowed_pool(facts, prof, rag_chunks=rag_chunks)

        # Verify Config A
        resp_a = entry["config_a"]["response"]
        lat_a_list.append(entry["config_a"]["latency_s"])
        claims_a = extract_numeric_claims(resp_a)
        ungrounded_a = []
        ungrounded_a_2 = []
        for c in claims_a:
            ok1, ref = is_grounded(c["value"], pool_a, tol_rel=0.01)
            ok2, _ = is_grounded(c["value"], pool_a, tol_rel=0.02)
            c["grounded_1pct"] = ok1
            c["nearest_ref"] = ref
            if not ok1:
                cat = categorize_error(c)
                c["error_category"] = cat
                ungrounded_a.append(c)
                err_cat_a[cat] += 1
            if not ok2:
                ungrounded_a_2.append(c)

        ej_a = 1 if len(ungrounded_a) > 0 else 0
        ej_a_list.append(ej_a)
        ej_a_2pct.append(1 if len(ungrounded_a_2) > 0 else 0)
        claims_a_total += len(claims_a)
        ungrounded_a_total += len(ungrounded_a)

        # Verify Config B
        resp_b = entry["config_b"]["response"]
        lat_b_list.append(entry["config_b"]["latency_s"])
        claims_b = extract_numeric_claims(resp_b)
        ungrounded_b = []
        ungrounded_b_2 = []
        for c in claims_b:
            ok1, ref = is_grounded(c["value"], pool_b, tol_rel=0.01)
            ok2, _ = is_grounded(c["value"], pool_b, tol_rel=0.02)
            c["grounded_1pct"] = ok1
            c["nearest_ref"] = ref
            if not ok1:
                cat = categorize_error(c)
                c["error_category"] = cat
                ungrounded_b.append(c)
                err_cat_b[cat] += 1
            if not ok2:
                ungrounded_b_2.append(c)

        ej_b = 1 if len(ungrounded_b) > 0 else 0
        ej_b_list.append(ej_b)
        ej_b_2pct.append(1 if len(ungrounded_b_2) > 0 else 0)
        claims_b_total += len(claims_b)
        ungrounded_b_total += len(ungrounded_b)

        eval_rows.append(
            {
                "scenario_id": sc_id,
                "profile_label": prof["label"],
                "meal_file": entry["meal_file"],
                "meal_kcal": facts["meal_summary"]["energy_kcal"],
                "tdee_kcal": facts["user_profile"]["tdee_kcal"],
                "target_kcal": facts["user_profile"]["daily_energy_target_kcal"],
                "config_a": {
                    "latency_s": entry["config_a"]["latency_s"],
                    "n_claims": len(claims_a),
                    "n_ungrounded": len(ungrounded_a),
                    "e_j": ej_a,
                    "ungrounded_claims": ungrounded_a,
                },
                "config_b": {
                    "latency_s": entry["config_b"]["latency_s"],
                    "n_claims": len(claims_b),
                    "n_ungrounded": len(ungrounded_b),
                    "e_j": ej_b,
                    "ungrounded_claims": ungrounded_b,
                },
            }
        )

    n_r = len(eval_rows)
    k_a = sum(ej_a_list)
    k_b = sum(ej_b_list)
    hr_a = round(k_a / n_r * 100.0, 2)
    hr_b = round(k_b / n_r * 100.0, 2)
    ci_a = wilson_ci_95(k_a, n_r)
    ci_b = wilson_ci_95(k_b, n_r)

    # Paired McNemar counts: b = (A=1, B=0), c = (A=0, B=1)
    mcn_b = sum(1 for a, b in zip(ej_a_list, ej_b_list) if a == 1 and b == 0)
    mcn_c = sum(1 for a, b in zip(ej_a_list, ej_b_list) if a == 0 and b == 1)
    p_mcnemar = mcnemar_exact_p(mcn_b, mcn_c)

    summary = {
        "model": MODEL_NAME,
        "embed_model": EMBED_MODEL,
        "temperature": TEMPERATURE,
        "n_scenarios": n_r,
        "tolerance_rel": 0.01,
        "config_a": {
            "name": "Direct LLM (Không Rule Engine, không RAG)",
            "hallucinated_responses": k_a,
            "total_responses": n_r,
            "hr_pct": hr_a,
            "wilson_95_ci_pct": list(ci_a),
            "hr_pct_2pct_tol": round(sum(ej_a_2pct) / n_r * 100.0, 2),
            "total_numeric_claims": claims_a_total,
            "ungrounded_claims": ungrounded_a_total,
            "claim_error_rate_pct": round(ungrounded_a_total / max(1, claims_a_total) * 100.0, 2),
            "latency_mean_s": round(float(np.mean(lat_a_list)), 2),
            "latency_p50_s": round(float(np.median(lat_a_list)), 2),
            "latency_p95_s": round(float(np.percentile(lat_a_list, 95)), 2),
            "error_categories": dict(err_cat_a.most_common()),
        },
        "config_b": {
            "name": "Kiến trúc đề xuất (Rule Engine JSON + Contract Prompt + RAG)",
            "hallucinated_responses": k_b,
            "total_responses": n_r,
            "hr_pct": hr_b,
            "wilson_95_ci_pct": list(ci_b),
            "hr_pct_2pct_tol": round(sum(ej_b_2pct) / n_r * 100.0, 2),
            "total_numeric_claims": claims_b_total,
            "ungrounded_claims": ungrounded_b_total,
            "claim_error_rate_pct": round(ungrounded_b_total / max(1, claims_b_total) * 100.0, 2),
            "latency_mean_s": round(float(np.mean(lat_b_list)), 2),
            "latency_p50_s": round(float(np.median(lat_b_list)), 2),
            "latency_p95_s": round(float(np.percentile(lat_b_list, 95)), 2),
            "error_categories": dict(err_cat_b.most_common()),
        },
        "paired_mcnemar": {
            "a_fail_b_pass": mcn_b,
            "a_pass_b_fail": mcn_c,
            "exact_p_value": p_mcnemar,
        },
        "meals": meals,
        "scenarios": eval_rows,
    }
    RESULTS_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Step 6: Write human-readable 60-response audit Markdown
    lines = [
        "# V3 / RQ7 Audit Log — 60 Phản Hồi Thực Nghiệm Chống Ảo Giác Số Liệu",
        "",
        f"- **Model:** `{MODEL_NAME}` (`T = {TEMPERATURE}`)",
        f"- **Config (A) Direct LLM:** `HR = {hr_a:.2f}%` ({k_a}/{n_r}), 95% Wilson CI: `[{ci_a[0]:.2f}%, {ci_a[1]:.2f}%]`, Ungrounded claims: `{ungrounded_a_total}/{claims_a_total}` ({summary['config_a']['claim_error_rate_pct']:.2f}%)",
        f"- **Config (B) Hybrid RAG:** `HR = {hr_b:.2f}%` ({k_b}/{n_r}), 95% Wilson CI: `[{ci_b[0]:.2f}%, {ci_b[1]:.2f}%]`, Ungrounded claims: `{ungrounded_b_total}/{claims_b_total}` ({summary['config_b']['claim_error_rate_pct']:.2f}%)",
        f"- **Paired McNemar exact p-value:** `{p_mcnemar:.3e}` (`A=1,B=0: {mcn_b}`, `A=0,B=1: {mcn_c}`)",
        "",
    ]
    for row in eval_rows:
        sc_id = row["scenario_id"]
        entry = ckpt["scenarios"][sc_id]
        lines.append(f"## {sc_id} — {row['profile_label']} | {row['meal_file']}")
        lines.append(
            f"- **Ground-Truth Facts:** Meal=`{row['meal_kcal']} kcal`, BMR=`{entry['facts']['user_profile']['bmr_kcal']} kcal`, "
            f"TDEE=`{row['tdee_kcal']} kcal`, Target=`{row['target_kcal']} kcal`, "
            f"BMI=`{entry['facts']['user_profile']['bmi']}`, "
            f"Na=`{entry['facts']['meal_summary']['micronutrients']['sodium_mg']} mg`, "
            f"P/F/C=`{entry['facts']['meal_summary']['macronutrients']['protein_g']}/{entry['facts']['meal_summary']['macronutrients']['fat_g']}/{entry['facts']['meal_summary']['macronutrients']['carbs_g']} g`"
        )
        lines.append(
            f"- **Config (A):** `e_j={row['config_a']['e_j']}` | ungrounded `{row['config_a']['n_ungrounded']}/{row['config_a']['n_claims']}` | latency `{row['config_a']['latency_s']}s`"
        )
        if row["config_a"]["ungrounded_claims"]:
            for uc in row["config_a"]["ungrounded_claims"][:8]:
                lines.append(f"  - ❌ `{uc['raw']}` (nearest ref: `{uc['nearest_ref']}`, cat: *{uc['error_category']}*) — `...{uc['snippet']}...`")
        lines.append(
            f"- **Config (B):** `e_j={row['config_b']['e_j']}` | ungrounded `{row['config_b']['n_ungrounded']}/{row['config_b']['n_claims']}` | latency `{row['config_b']['latency_s']}s`"
        )
        if row["config_b"]["ungrounded_claims"]:
            for uc in row["config_b"]["ungrounded_claims"][:8]:
                lines.append(f"  - ⚠️ `{uc['raw']}` (nearest ref: `{uc['nearest_ref']}`, cat: *{uc['error_category']}*) — `...{uc['snippet']}...`")
        lines.append("")
        lines.append("<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>")
        lines.append("\n### Config (A) Direct LLM\n")
        lines.append(entry["config_a"]["response"])
        lines.append("\n### Config (B) Hybrid Rule Engine + Contract + RAG\n")
        lines.append(entry["config_b"]["response"])
        lines.append("\n</details>\n")

    AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")

    # Print final summary table
    print("\n================ FINAL V3 / RQ7 SUMMARY ================")
    print(f"Config (A) Direct LLM : HR = {hr_a:.2f}% ({k_a}/{n_r}) | 95% Wilson CI [{ci_a[0]:.2f}%, {ci_a[1]:.2f}%] | Claims err: {ungrounded_a_total}/{claims_a_total} ({summary['config_a']['claim_error_rate_pct']:.2f}%) | Lat mean/p50/p95: {summary['config_a']['latency_mean_s']}/{summary['config_a']['latency_p50_s']}/{summary['config_a']['latency_p95_s']}s")
    print(f"Config (B) Hybrid RAG : HR = {hr_b:.2f}% ({k_b}/{n_r}) | 95% Wilson CI [{ci_b[0]:.2f}%, {ci_b[1]:.2f}%] | Claims err: {ungrounded_b_total}/{claims_b_total} ({summary['config_b']['claim_error_rate_pct']:.2f}%) | Lat mean/p50/p95: {summary['config_b']['latency_mean_s']}/{summary['config_b']['latency_p50_s']}/{summary['config_b']['latency_p95_s']}s")
    print(f"Paired McNemar exact p-value = {p_mcnemar:.3e} (A fail / B pass = {mcn_b}, A pass / B fail = {mcn_c})")
    print(f"Config (A) top error categories: {summary['config_a']['error_categories']}")
    print(f"Config (B) top error categories: {summary['config_b']['error_categories']}")
    print(f"Saved results -> {RESULTS_JSON}")
    print(f"Saved audit   -> {AUDIT_MD}")


if __name__ == "__main__":
    main()
