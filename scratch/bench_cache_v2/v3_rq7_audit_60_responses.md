# V3 / RQ7 Audit Log — 60 Phản Hồi Thực Nghiệm Chống Ảo Giác Số Liệu

- **Model:** `models/gemini-3.5-flash-lite` (`T = 0.0`)
- **Config (A) Direct LLM:** `HR = 100.00%` (30/30), 95% Wilson CI: `[88.65%, 100.00%]`, Ungrounded claims: `180/389` (46.27%)
- **Config (B) Hybrid RAG:** `HR = 0.00%` (0/30), 95% Wilson CI: `[0.00%, 11.35%]`, Ungrounded claims: `0/408` (0.00%)
- **Paired McNemar exact p-value:** `1.863e-09` (`A=1,B=0: 30`, `A=0,B=1: 0`)

## P01_M1_BunBoHue — Nam 22t, thiếu cân, vận động nhẹ, tăng cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1528.8 kcal`, TDEE=`2102.1 kcal`, Target=`2602.1 kcal`, BMI=`17.6`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `4/13` | latency `1.997s`
  - ❌ `2.530 kcal` (nearest ref: `2602.1`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...cân, mục tiêu nạp vào của bạn là **2.530 kcal/ngày** (chia đều cho 3 bữa chính l...`
  - ❌ `650 - 750 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ủa bạn cung cấp ước lượng khoảng **650 - 750 kcal**, bao gồm khoảng 35g protein, 20g...`
  - ❌ `650 - 750 kcal` (nearest ref: `759.1`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ủa bạn cung cấp ước lượng khoảng **650 - 750 kcal**, bao gồm khoảng 35g protein, 20g...`
  - ❌ `35g` (nearest ref: `34.3`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...**650 - 750 kcal**, bao gồm khoảng 35g protein, 20g chất béo, 90g tinh bộ...`
- **Config (B):** `e_j=0` | ungrounded `0/18` | latency `3.932s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ (Nam, 22 tuổi, 1.75m, 54kg, gầy) và mục tiêu tăng cân, nhu cầu năng lượng mỗi ngày của bạn (TDEE) vào khoảng **2.030 kcal**, và để tăng cân, mục tiêu nạp vào của bạn là **2.530 kcal/ngày** (chia đều cho 3 bữa chính là khoảng 843 kcal/bữa). Bữa ăn gồm Bún bò Huế (759.1g) và Rau (83.5g) của bạn cung cấp ước lượng khoảng **650 - 750 kcal**, bao gồm khoảng 35g protein, 20g chất béo, 90g tinh bột, cùng một lượng đáng kể natri (do nước dùng đậm đà) và cholesterol.

Bữa ăn này đáp ứng khoảng **25-30% tổng năng lượng ngày**, là một mức tương đối phù hợp cho một bữa chính nhưng chưa đạt mức dư dả để tối ưu việc tăng cân (hơi thấp hơn mục tiêu 843 kcal/bữa). Điểm cộng lớn là món Bún bò Huế cung cấp nguồn protein và năng lượng tốt, kèm rau xanh giúp bổ sung chất xơ. Tuy nhiên, lượng natri trong nước dùng có thể khá cao, không lý tưởng nếu tiêu thụ thường xuyên.

Để tối ưu hóa bữa ăn này cho mục tiêu tăng cân lành mạnh, bạn nên **gọi thêm một đĩa thịt bò tái hoặc chả cua** để tăng lượng protein và calo, đồng thời **ăn kèm nhiều rau giá hơn** để bù đắp vi chất. Hãy hạn chế húp cạn nước dùng để kiểm soát lượng muối (natri) nạp vào cơ thể, và có thể bổ sung thêm một ly sữa hoặc một quả chuối sau bữa ăn để dễ dàng đạt thặng dư calo cần thiết.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên thông tin về cơ thể (BMI 17.6) và mục tiêu tăng cân (`gain`) với mức năng lượng mục tiêu hằng ngày là 2602.1 kcal, bữa ăn hiện tại của bạn cung cấp 706.6 kcal, chiếm khoảng 27.2% nhu cầu năng lượng, là một mức đóng góp năng lượng rất hợp lý cho một bữa chính. Bữa ăn mang lại lượng protein đáng kể (44.5 g) giúp hỗ trợ quá trình phát triển khối cơ.

Tuy nhiên, hệ thống ghi nhận 2 điểm cần lưu ý từ các cảnh báo:
- **Hàm lượng Natri:** Lượng natri trong bữa ăn đạt 1189.6 mg, vượt ngưỡng cảnh báo 1000 mg và chiếm hơn 50% giới hạn tối đa cả ngày. Lượng muối tương đương trong món ăn là 6.8 g.
- **Tỷ lệ đa lượng (P:L:C):** Tỷ lệ sinh năng lượng của bữa ăn là 25% protein, 34% chất béo và 40% tinh bột, có sự chênh lệch so với dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%) do bữa ăn này giàu đạm và chất béo hơn.

Để cân bằng hơn cho các bữa ăn tiếp theo và hỗ trợ mục tiêu tăng cân lành mạnh, bạn có thể áp dụng một số điều chỉnh sau:
- Khi thưởng thức các món nước như bún bò, bạn có thể hạn chế húp hết phần nước dùng để giảm bớt lượng natri và muối nạp vào cơ thể.
- Tăng cường bổ sung thêm rau xanh tươi để gia tăng chất xơ và vi chất.
- Đảm bảo uống đủ nước lọc trong ngày và duy trì chế độ tập luyện phù hợp để tối ưu hóa quá trình tăng cân, tăng cơ.

</details>

## P01_M2_ComSuon — Nam 22t, thiếu cân, vận động nhẹ, tăng cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1528.8 kcal`, TDEE=`2102.1 kcal`, Target=`2602.1 kcal`, BMI=`17.6`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `6/12` | latency `2.365s`
  - ❌ `1.450 kcal` (nearest ref: `1528.8`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...rao đổi chất cơ bản (BMR) khoảng **1.450 kcal** và Tổng năng lượng tiêu hao hằng...`
  - ❌ `2.494 kcal` (nearest ref: `2602.1`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...tiêu hằng ngày của bạn là khoảng **2.494 kcal** (chia đều khoảng 600-800 kcal/bữ...`
  - ❌ `600-800 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ng **2.494 kcal** (chia đều khoảng 600-800 kcal/bữa chính). Bữa cơm tấm kèm canh b...`
  - ❌ `620 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...a dùng cung cấp ước lượng khoảng **620 kcal**, với 22g protein, 18g chất béo, ...`
  - ❌ `90g` (nearest ref: `100.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...**, với 22g protein, 18g chất béo, 90g tinh bột, 650mg natri và khoảng 50...`
  - ❌ `650mg` (nearest ref: `693.0`, cat: *Sai hàm lượng Natri (mg)*) — `...otein, 18g chất béo, 90g tinh bột, 650mg natri và khoảng 50mg cholesterol. ...`
- **Config (B):** `e_j=0` | ungrounded `0/14` | latency `1.861s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ của bạn (Nam, 22 tuổi, cao 175 cm, nặng 54 kg - thiếu cân), chỉ số trao đổi chất cơ bản (BMR) khoảng **1.450 kcal** và Tổng năng lượng tiêu hao hằng ngày (TDEE) ở mức vận động nhẹ là khoảng **1.994 kcal**. Với mục tiêu tăng cân, lượng calo mục tiêu hằng ngày của bạn là khoảng **2.494 kcal** (chia đều khoảng 600-800 kcal/bữa chính). Bữa cơm tấm kèm canh bạn vừa dùng cung cấp ước lượng khoảng **620 kcal**, với 22g protein, 18g chất béo, 90g tinh bột, 650mg natri và khoảng 50mg cholesterol. 

Bữa ăn này đáp ứng khoảng **25% nhu cầu calo** cả ngày của bạn, đây là mức năng lượng hợp lý cho một bữa chính. Tuy nhiên, tỷ lệ chất đạm (protein) trong suất cơm tấm hiện tại còn khá thấp so với nhu cầu xây dựng cơ bắp để tăng cân lành mạnh, trong khi lượng tinh bột và chất béo từ dầu mỡ/da thịt lại chiếm ưu bì. 

Để tối ưu hóa quá trình tăng cân, bạn cần lưu ý bổ sung thêm nguồn đạm chất lượng cao trong các bữa ăn tới để tránh việc tăng cân nhưng lại tích mỡ thừa. Bạn nên tăng gấp đôi lượng thịt (thêm sườn, bì, trứng ốp la hoặc chả) vào đĩa cơm tấm, đồng thời giảm bớt một chút cơm trắng và uống thêm một ly nước ép hoa quả hoặc sữa để bổ sung vi chất.

Hãy duy trì việc ăn uống đầy đủ 3 bữa chính và 2 bữa phụ mỗi ngày, kết hợp tập luyện kháng lực nhẹ nhàng để đạt hiệu quả tăng cân bền vững nhé!

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn! Dựa trên thông tin bữa ăn gồm Cơm tấm và Canh, bữa ăn này cung cấp **493.8 kcal**, đáp ứng **19.0%** mục tiêu năng lượng hằng ngày của bạn. Với mục tiêu tăng cân (`gain`) và thể trạng hiện tại, bữa ăn đóng góp các chất dinh dưỡng đa lượng bao gồm **22.4 g** protein, **15.2 g** chất béo và **69.4 g** carbohydrate. 

Hệ thống ghi nhận một cảnh báo mức độ thấp về tỷ lệ sinh năng lượng P:L:C (18% : 27% : 55%). Tỷ lệ này lệch nhẹ ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%) do hàm lượng chất béo có phần nhỉnh hơn một chút so với mức khuyến nghị chuẩn, tuy nhiên đây chỉ là cơ cấu năng lượng của riêng bữa ăn này và không phản ánh toàn bộ chế độ ăn của bạn.

Để hỗ trợ tốt hơn cho mục tiêu tăng cân và cải thiện thể trạng, bạn có thể cân bằng lại khẩu phần bằng cách tăng cường bổ sung thêm các thực phẩm giàu đạm lành mạnh (như thịt nạc, cá, trứng) hoặc thêm rau xanh để bữa ăn thêm phong phú dưỡng chất mà không lo ngại việc mất cân đối năng lượng. Chúc bạn luôn duy trì chế độ dinh dưỡng khoa học và đạt được mục tiêu sức khỏe của mình!

</details>

## P01_M3_HomeCook14 — Nam 22t, thiếu cân, vận động nhẹ, tăng cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1528.8 kcal`, TDEE=`2102.1 kcal`, Target=`2602.1 kcal`, BMI=`17.6`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `8/13` | latency `1.968s`
  - ❌ `2.400 kcal` (nearest ref: `2602.1`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...g lượng hàng ngày của bạn khoảng **2.400 kcal** (BMR ~1.450 kcal, TDEE ~1.900 kc...`
  - ❌ `1.450 kcal` (nearest ref: `1528.8`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ủa bạn khoảng **2.400 kcal** (BMR ~1.450 kcal, TDEE ~1.900 kcal). Bữa ăn gồm Cơm...`
  - ❌ `1.900 kcal` (nearest ref: `2000.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...400 kcal** (BMR ~1.450 kcal, TDEE ~1.900 kcal). Bữa ăn gồm Cơm (275g), Thịt bò (...`
  - ❌ `780 kcal` (nearest ref: `800.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... (70g) cung cấp ước lượng khoảng **780 kcal**, bao gồm: ~45g Protein, ~18g Chấ...`
  - ❌ `45g` (nearest ref: `47.7`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ợng khoảng **780 kcal**, bao gồm: ~45g Protein, ~18g Chất béo, ~115g Tinh...`
  - ❌ `18g` (nearest ref: `17.6`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...80 kcal**, bao gồm: ~45g Protein, ~18g Chất béo, ~115g Tinh bột, cùng lượ...`
  - ❌ `115g` (nearest ref: `118.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...gồm: ~45g Protein, ~18g Chất béo, ~115g Tinh bột, cùng lượng vừa phải Natr...`
  - ❌ `32.5%` (nearest ref: `30.5`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...terol. Bữa ăn này đáp ứng khoảng **32.5%** tổng năng lượng mục tiêu cả ngày...`
- **Config (B):** `e_j=0` | ungrounded `0/14` | latency `2.471s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên thể trạng nam, 22 tuổi, cao 175 cm, nặng 54 kg (thiếu cân), mức độ vận động nhẹ và mục tiêu tăng cân (+500 kcal), nhu cầu năng lượng hàng ngày của bạn khoảng **2.400 kcal** (BMR ~1.450 kcal, TDEE ~1.900 kcal). Bữa ăn gồm Cơm (275g), Thịt bò (145g) và Chả lụa (70g) cung cấp ước lượng khoảng **780 kcal**, bao gồm: ~45g Protein, ~18g Chất béo, ~115g Tinh bột, cùng lượng vừa phải Natri và Cholesterol. Bữa ăn này đáp ứng khoảng **32.5%** tổng năng lượng mục tiêu cả ngày, là một tỷ lệ hợp lý cho một bữa chính.

Về mặt tích cực, bữa ăn cung cấp nguồn protein chất lượng cao từ thịt bò và chả lụa hỗ trợ phát triển cơ bắp, kết hợp lượng tinh bột dồi dào từ cơm giúp bạn nạp năng lượng hiệu quả để tăng cân. Tuy nhiên, bữa ăn này **thiếu hụt trầm trọng chất xơ, vitamin và khoáng chất** do hoàn toàn vắng bóng rau xanh và trái cây, có thể gây khó tiêu và không cân đối dinh dưỡng lâu dài. Lượng chất béo và natri cũng hơi cao từ các sản phẩm chế biến sẵn (chả lụa).

Để tối ưu hóa quá trình tăng cân lành mạnh, bạn nên bổ sung thêm một bát canh rau hoặc khoảng 100g rau luộc/salad vào bữa ăn này để tăng cường vi chất và hỗ trợ tiêu hóa. Ngoài ra, hãy thêm một ít chất béo tốt (như dầu ô-liu rưới lên rau hoặc vài lát bơ) để dễ dàng đạt thặng dư calo, đồng thời uống đủ nước để cơ thể hấp thụ dinh dưỡng tốt nhất.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, với mục tiêu tăng cân (`gain`) cùng thể trạng hiện tại (BMI 17.6), bữa ăn này cung cấp năng lượng là **655.2 kcal**, đạt **25.2%** nhu cầu năng lượng mục tiêu hằng ngày của bạn (**2602.1 kcal**). Đây là một bữa ăn giàu dưỡng chất với lượng protein đạt **47.7 g**, giúp hỗ trợ rất tốt cho quá trình xây dựng cơ khối và cải thiện cân nặng.

Về các lưu ý từ hệ thống, cảnh báo `MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE` cho biết tỷ lệ phân bổ năng lượng từ các chất đa lượng trong bữa ăn là **30%** (protein), **21%** (chất béo) và **50%** (carbohydrate), lệch nhẹ ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Đây chỉ là cờ tham chiếu về cơ cấu năng lượng của riêng bữa ăn này, phản ánh hàm lượng đạm và chất béo cao hơn một chút so với mức tiêu chuẩn chung, hoàn toàn không phải là chẩn đoán mất cân bằng dinh dưỡng cho toàn bộ chế độ ăn của bạn.

Để duy trì lối sống lành mạnh và đạt hiệu quả tăng cân tối ưu, bạn có thể cân nhắc một số điều chỉnh nhỏ sau:
- Bổ sung thêm rau xanh và trái cây tươi vào bữa ăn để cân đối lại tỷ lệ tinh bột và tăng cường vitamin, khoáng chất thiết yếu.
- Đảm bảo uống đủ nước và duy trì thói quen tập luyện thể lực phù hợp với thể trạng gầy để kích thích sự phát triển cơ bắp.

Chúc bạn luôn giữ gìn sức khỏe và đạt được mục tiêu cân nặng đã đề ra!

</details>

## P02_M1_BunBoHue — Nữ 24t, bình thường, ít vận động, giữ cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1249.0 kcal`, TDEE=`1498.8 kcal`, Target=`1498.8 kcal`, BMI=`20.7`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `5/13` | latency `1.919s`
  - ❌ `1,650 kcal` (nearest ref: `1498.8`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ì cân nặng (TDEE) của bạn khoảng **1,650 kcal/ngày**. Bữa ăn với Bún bò Huế (759...`
  - ❌ `650 - 750 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...83.5g) cung cấp ước lượng khoảng **650 - 750 kcal**, chiếm tới **40-45% tổng năng lư...`
  - ❌ `650 - 750 kcal` (nearest ref: `759.1`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...83.5g) cung cấp ước lượng khoảng **650 - 750 kcal**, chiếm tới **40-45% tổng năng lư...`
  - ❌ `40-45%` (nearest ref: `44.5`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...ng **650 - 750 kcal**, chiếm tới **40-45% tổng năng lượng cả ngày**, cùng lư...`
  - ❌ `35-40g` (nearest ref: `34.3`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ng cả ngày**, cùng lượng protein (~35-40g), chất béo (~20-25g), tinh bột (~8...`
- **Config (B):** `e_j=0` | ungrounded `0/10` | latency `2.297s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nữ, 24 tuổi, 160cm, 53kg, ít vận động), nhu cầu năng lượng duy trì cân nặng (TDEE) của bạn khoảng **1,650 kcal/ngày**. Bữa ăn với Bún bò Huế (759g) và rau sống (83.5g) cung cấp ước lượng khoảng **650 - 750 kcal**, chiếm tới **40-45% tổng năng lượng cả ngày**, cùng lượng protein (~35-40g), chất béo (~20-25g), tinh bột (~80-90g), lượng natri cao từ nước dùng và một chút cholesterol từ thịt bò/giò heo.

Bữa ăn này khá cân đối về năng lượng cho một bữa chính nhưng **lượng natri (muối) và chất béo bão hòa có xu hướng vượt ngưỡng khuyến nghị** cho một bữa ăn duy nhất, chủ yếu do phần nước dùng đậm đà và các loại thịt giàu chất béo. Nếu bạn ăn thường xuyên mà không kiểm soát, điều này có thể gây tích nước, tăng huyết áp nhẹ và ảnh hưởng đến mục tiêu giữ cân lâu dài.

Để cân đối dinh dưỡng, bạn nên **hạn chế húp cạn nước dùng** khi ăn bún bò Huế để cắt giảm lượng muối và chất béo dư thừa, đồng thời tận dụng tối đa phần rau sống được cung cấp để bổ sung chất xơ và vitamin. Trong các bữa ăn còn lại trong ngày, hãy ưu tiên thực phẩm thanh đạm, ít gia vị mặn, uống nhiều nước lọc và tăng cường vận động nhẹ nhàng để duy trì vóc dáng săn chắc.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, với mục tiêu duy trì cân nặng (TDEE: 1498.8 kcal), bữa ăn này cung cấp 706.6 kcal, chiếm khoảng 47.1% tổng năng lượng khuyến nghị cả ngày. Đây là một mức năng lượng hợp lý cho một bữa ăn chính, giúp bạn cung cấp đủ năng lượng hoạt động mà vẫn kiểm soát tốt trọng lượng cơ thể theo đúng thể trạng hiện tại (BMI 20.7).

Tuy nhiên, hệ thống ghi nhận một số điểm cần lưu ý từ các cảnh báo:
- **Hàm lượng Natri (1189.6 mg):** Chiếm hơn 50% giới hạn tối đa cả ngày (vượt ngưỡng cảnh báo 1000.0 mg). Lượng muối và natri cao chủ yếu đến từ phần nước dùng của các món bún phở truyền thống.
- **Tỷ lệ sinh năng lượng P:L:C (25% : 34% : 40%):** Có sự chênh lệch so với dải tham chiếu chuẩn (Protein cao hơn và Chất béo nhỉnh hơn, trong khi Carbohydrate thấp hơn chút). Đây là đặc điểm thông dụng của các món bún giàu đạm từ thịt.

Để cân bằng hơn cho các bữa ăn tiếp theo trong ngày, bạn có thể áp dụng một số điều chỉnh lối sống lành mạnh:
- **Giảm lượng nước dùng:** Khi thưởng thức các món bún nước, bạn nên hạn chế húp hết phần nước dùng để kiểm soát lượng natri nạp vào cơ thể.
- **Tăng cường chất xơ:** Bổ sung thêm nhiều rau xanh tươi sống (như bắp chuối, giá đỗ, rau thơm thường đi kèm) để cân đối lại tỷ lệ chất xơ và vitamin.
- **Uống đủ nước:** Tăng cường uống nước lọc trong ngày để hỗ trợ quá trình chuyển hóa và đào thải natri dư thừa hiệu quả.

</details>

## P02_M2_ComSuon — Nữ 24t, bình thường, ít vận động, giữ cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1249.0 kcal`, TDEE=`1498.8 kcal`, Target=`1498.8 kcal`, BMI=`20.7`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `2/3` | latency `1.878s`
  - ❌ `1.470 kcal` (nearest ref: `1498.8`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...EE) để giữ cân của bạn là khoảng **1.470 kcal/ngày**. Bữa cơm tấm kèm canh này ư...`
  - ❌ `650 kcal` (nearest ref: `693.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...anh này ước tính cung cấp khoảng **650 kcal**, chiếm gần **44 %** tổng nhu cầu...`
- **Config (B):** `e_j=0` | ungrounded `0/12` | latency `2.146s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nữ, 24 tuổi, 160 cm, 53 kg, ít vận động), mức năng lượng tiêu hao hàng ngày (TDEE) để giữ cân của bạn là khoảng **1.470 kcal/ngày**. Bữa cơm tấm kèm canh này ước tính cung cấp khoảng **650 kcal**, chiếm gần **44
%** tổng nhu cầu năng lượng cả ngày, cùng lượng lớn tinh bột, chất béo (nếu cơm tấm có mỡ hành, sườn mỡ) và một lượng natri đáng kể. 

Điểm cần lưu ý là bữa ăn này có tỷ lệ tinh bột và chất béo khá cao, trong khi lượng chất xơ từ canh có thể chưa đủ để cân bằng, dễ khiến bạn nhanh đói hoặc tích tụ mỡ thừa nếu ít vận động. Tuy không quá vượt ngưỡng cho một bữa chính, nhưng nếu các bữa khác trong ngày bạn ăn uống không kiểm soát, nguy cơ dư thừa năng lượng là rất rõ ràng.

Để cân đối dinh dưỡng, bạn nên tăng cường thêm rau xanh hoặc dưa leo vào đĩa cơm để bổ sung chất xơ và vitamin, đồng thời hạn chế bớt mỡ hành hoặc nước mắm chan quá mặn để giảm lượng natri và chất béo xấu. Trong bữa tối, hãy ưu tiên các món luộc/hấp, nhiều rau củ và protein nạc (như ức gà, đậu hũ) thay vì tinh bột nhanh.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn! Bữa ăn gồm Cơm tấm (Broken rice) và Canh (Soup) của bạn cung cấp tổng năng lượng là `493.8 kcal`, đạt `32.9%` mục tiêu năng lượng hằng ngày (`1498.8 kcal`). Đây là một mức năng lượng rất phù hợp cho một bữa ăn chính, giúp bạn duy trì tốt thể trạng hiện tại với chỉ số BMI là `20.7`.

Về các cảnh báo của hệ thống, hệ thống ghi nhận mã `MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE` ở mức độ nhẹ (`LOW`). Cụ thể, tỷ lệ sinh năng lượng từ Protein - Lipid - Carbohydrate của bữa ăn là `18% : 27% : 55%`, có sự chênh lệch nhẹ so với dải tham chiếu chuẩn quốc gia (Protein: 13-20%, Lipid: 20-25%, Carbohydrate: 55-65%). Cờ này chỉ phản ánh cơ cấu năng lượng của riêng bữa ăn này (hơi lệch nhẹ về chất béo so với chuẩn tham chiếu) chứ không phải là sự mất cân bằng của toàn bộ chế độ ăn trong ngày.

Để bữa ăn thêm phần cân đối và lành mạnh, bạn có thể áp dụng một số điều chỉnh lối sống đơn giản như sau:
- **Tăng cường rau xanh:** Khi thưởng thức món cơm tấm và canh, hãy dùng kèm nhiều rau củ tươi hoặc xà lách để bổ sung chất xơ và vi chất tự nhiên.
- **Cân đối lượng nước dùng:** Hạn chế húp toàn bộ nước canh nếu không cần thiết để kiểm soát lượng muối nạp vào cơ thể.
- **Duy trì vận động:** Tiếp tục duy trì lối sống năng động kết hợp các bài tập nhẹ nhàng để hỗ trợ mục tiêu duy trì cân nặng ổn định.

Chúc bạn luôn có những bữa ăn ngon miệng và duy trì sức khỏe tối ưu!

</details>

## P02_M3_HomeCook14 — Nữ 24t, bình thường, ít vận động, giữ cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1249.0 kcal`, TDEE=`1498.8 kcal`, Target=`1498.8 kcal`, BMI=`20.7`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `8/17` | latency `2.212s`
  - ❌ `1.560 kcal` (nearest ref: `1498.8`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ì cân nặng (TDEE) của bạn khoảng **1.560 kcal/ngày** (BMR khoảng 1.300 kcal). Ph...`
  - ❌ `1.300 kcal` (nearest ref: `1249.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ng **1.560 kcal/ngày** (BMR khoảng 1.300 kcal). Phân bổ cho 3 bữa chính, mỗi bữa...`
  - ❌ `520 kcal` (nearest ref: `500.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ính, mỗi bữa nên cung cấp khoảng **520 kcal**.  Bữa ăn hiện tại của bạn gồm Cơ...`
  - ❌ `685 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... (70g) cung cấp ước lượng khoảng **685 kcal** (trong đó có ~38g Protein, ~14g ...`
  - ❌ `38g` (nearest ref: `38.6`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `... khoảng **685 kcal** (trong đó có ~38g Protein, ~14g Chất béo, ~102g Tinh...`
  - ❌ `102g` (nearest ref: `100.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ó có ~38g Protein, ~14g Chất béo, ~102g Tinh bột, ~580mg Natri và lượng ch...`
  - ❌ `580mg` (nearest ref: `641.9`, cat: *Sai hàm lượng Natri (mg)*) — `...n, ~14g Chất béo, ~102g Tinh bột, ~580mg Natri và lượng cholesterol vừa phả...`
  - ❌ `33%` (nearest ref: `30.5`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...**, cao hơn mức chuẩn cho một bữa (33%), nhưng vẫn nằm trong giới hạn chấ...`
- **Config (B):** `e_j=0` | ungrounded `0/11` | latency `2.129s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn! Dựa trên hồ sơ của bạn (Nữ, 24 tuổi, 160 cm, 53 kg, ít vận động), nhu cầu năng lượng duy trì cân nặng (TDEE) của bạn khoảng **1.560 kcal/ngày** (BMR khoảng 1.300 kcal). Phân bổ cho 3 bữa chính, mỗi bữa nên cung cấp khoảng **520 kcal**.

Bữa ăn hiện tại của bạn gồm Cơm (275,1g), Thịt bò (145,4g) và Chả lụa (70g) cung cấp ước lượng khoảng **685 kcal** (trong đó có ~38g Protein, ~14g Chất béo, ~102g Tinh bột, ~580mg Natri và lượng cholesterol vừa phải từ thịt bò). Bữa ăn này chiếm khoảng **44% tổng năng lượng cả ngày**, cao hơn mức chuẩn cho một bữa (33%), nhưng vẫn nằm trong giới hạn chấp nhận được nếu các bữa khác bạn ăn nhẹ hơn. Điểm cộng lớn là lượng protein rất dồi dào, hỗ trợ tốt cho cơ bắp, tuy nhiên lượng tinh bột (cơm) và năng lượng tổng thể hơi cao so với mục tiêu giữ cân của dân văn phòng ít vận động.

Điểm cần lưu ý là bữa ăn này **hoàn toàn thiếu vắng chất xơ** từ rau xanh và vitamin, việc dung nạp nhiều tinh bột tinh chế (cơm trắng) kết hợp với thịt đỏ có thể khiến bạn nhanh chóng cảm thấy nặng bụng, buồn ngủ vào buổi chiều và dễ tích mỡ nội tạng nếu duy trì lâu dài. 

**Lời khuyên điều chỉnh:** 
1. Ở các bữa ăn sau, bạn nên giảm lượng cơm xuống còn khoảng 150-200g và bổ sung thêm ít nhất 100g - 150g rau xanh luộc hoặc canh rau để tăng độ no và hỗ trợ tiêu hóa. 
2. Hãy ưu tiên các món rau có tính thanh mát như bầu, bí, rau cải hoặc dưa leo để cân bằng lại lượng đạm và tinh bột đậm đặc của bữa ăn này.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn! Bữa ăn này cung cấp tổng cộng **655.2 kcal**, tương đương **43.7%** nhu cầu năng lượng hàng ngày (`energy_coverage_pct`: 43.7%), rất phù hợp cho một bữa chính nhằm duy trì cân nặng ổn định (`goal`: maintain) ở độ tuổi của bạn. Bữa ăn nổi bật với lượng **Protein** đạt **47.7 g** (đáp ứng **95.4%** nhu cầu RNI), giúp nuôi dưỡng cơ bắp và tạo cảm giác no lâu.

Hệ thống ghi nhận một cảnh báo mức độ nhẹ: `MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE` với tỷ lệ sinh năng lượng từ Protein - Lipid - Glucid là **30:21:50** (so với dải tham chiếu chuẩn quốc gia là P: 13-20%, L: 20-25%, C: 55-65%). Điều này cho thấy bữa ăn của bạn có hàm lượng đạm cao hơn bình thường một chút do sự kết hợp từ thịt bò và giò chả, trong khi tỷ lệ chất béo và tinh bột vẫn ở mức cân đối. Đây là một cờ tham chiếu cấu trúc bữa ăn, hoàn toàn không phải là chẩn đoán mất cân bằng cho cả ngày.

Để bữa ăn thêm phần trọn vẹn và cân bằng hơn, bạn có thể áp dụng một số điều chỉnh lối sống và dinh dưỡng đơn giản như:
- **Bổ sung thêm rau xanh và trái cây tươi:** Việc này giúp tăng cường chất xơ, vitamin và khoáng chất, đồng thời tạo độ cân đối tốt hơn cho tỷ lệ các chất đa lượng trong khẩu phần.
- **Duy trì thói quen ăn uống điều độ:** Với mức năng lượng và hàm lượng dưỡng chất như hiện tại, bạn đang làm rất tốt việc kiểm soát khẩu phần để giữ gìn vóc dáng (`bmi`: 20.7). 

Chúc bạn luôn có những bữa ăn ngon miệng và đạt được mục tiêu sức khỏe của mình!

</details>

## P03_M1_BunBoHue — Nam 28t, bình thường, vận động vừa, giữ cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1600.0 kcal`, TDEE=`2480.0 kcal`, Target=`2480.0 kcal`, BMI=`22.3`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `4/11` | latency `2.561s`
  - ❌ `2.350 kcal` (nearest ref: `2480.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `... hằng ngày (TDEE) của bạn khoảng **2.350 kcal**. Một tô bún bò Huế đầy đặn kết h...`
  - ❌ `650 - 750 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...kết hợp rau xanh cung cấp khoảng **650 - 750 kcal**, chiếm gần 30% tổng năng lượng c...`
  - ❌ `650 - 750 kcal` (nearest ref: `759.1`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...kết hợp rau xanh cung cấp khoảng **650 - 750 kcal**, chiếm gần 30% tổng năng lượng c...`
  - ❌ `30-35g` (nearest ref: `34.3`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ổng năng lượng cả ngày, với khoảng 30-35g protein, 20-25g chất béo và một lư...`
- **Config (B):** `e_j=0` | ungrounded `0/15` | latency `2.328s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, là một chuyên gia dinh dưỡng, tôi xin đánh giá bữa ăn gồm 759.1g bún bò Huế và 83.5g rau sống của bạn. Dựa trên thể trạng nam, 28 tuổi, cao 172cm, nặng 66kg và vận động vừa, mức năng lượng tiêu hao hằng ngày (TDEE) của bạn khoảng **2.350 kcal**. Một tô bún bò Huế đầy đặn kết hợp rau xanh cung cấp khoảng **650 - 750 kcal**, chiếm gần 30% tổng năng lượng cả ngày, với khoảng 30-35g protein, 20-25g chất béo và một lượng tinh bột vừa phải.

Tuy nhiên, bữa ăn này có điểm cần lưu ý là hàm lượng **natri (muối) và chất béo bão hòa khá cao** từ nước dùng xương hầm, giò heo và các loại chả. Lượng natri trong một tô bún bò lớn như vậy có thể đáp ứng gần như toàn bộ nhu cầu natri khuyến nghị trong cả một ngày của bạn, điều này không tốt cho huyết áp nếu tiêu thụ thường xuyên. Bù lại, việc bổ sung thêm 83.5g rau sống là điểm cộng giúp tăng cường chất xơ và vitamin, hỗ trợ tiêu hóa.

Để cân đối dinh dưỡng và bảo vệ sức khỏe, trong các bữa ăn tiếp theo, bạn nên **hạn chế húp cạn nước dùng** để giảm lượng muối nạp vào và yêu cầu ít mỡ/giò hơn nếu có thể. Hãy duy trì thói quen ăn kèm nhiều rau xanh như bạn đang làm, đồng thời uống đủ nước và tăng cường vận động nhẹ nhàng sau bữa ăn để hệ tiêu hóa hoạt động tốt nhất.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên thông tin dinh dưỡng từ bữa ăn của bạn, năng lượng cung cấp là 706.6 kcal, chiếm khoảng 28.5% tổng nhu cầu năng lượng hàng ngày (TDEE 2480.0 kcal). Đây là một mức năng lượng khá phù hợp cho một bữa ăn chính để duy trì cân nặng ổn định ở nam giới trưởng thành.

Tuy nhiên, hệ thống đã ghi nhận một số cảnh báo quan trọng cần lưu ý:
- **Hàm lượng Natri:** Lượng Natri đạt 1189.6 mg, vượt ngưỡng cảnh báo 1000.0 mg và chiếm hơn 50% giới hạn tối đa cho phép trong ngày. Nguyên nhân chủ yếu đến từ nước dùng và thành phần của món bún bò Huế.
- **Cơ cấu năng lượng (P:L:C):** Tỷ lệ sinh năng lượng là 25% : 34% : 40% (Protein : Chất béo : Carbs), có sự chênh lệch so với dải tham chiếu chuẩn quốc gia (13-20% : 20-25% : 55-65%), với tỷ lệ chất béo và chất đạm cao hơn tiêu chuẩn khuyến nghị chung.

Để cân bằng lại dinh dưỡng và bảo vệ sức khỏe tim mạch, bạn có thể áp dụng một số điều chỉnh lối sống và thói quen ăn uống lành mạnh:
- **Hạn chế uống hết nước dùng:** Khi thưởng thức các món bún nước, bạn nên ưu tiên ăn cái (bún, thịt, rau) và hạn chế húp hết phần nước súp để giảm đáng kể lượng natri và chất béo nạp vào cơ thể.
- **Tăng cường rau xanh:** Bạn có thể bổ sung thêm nhiều loại rau sống hoặc rau nhúng tươi (như giá đỗ, bắp chuối, rau thơm) để tăng cường chất xơ, vi chất và độ ngon miệng mà không làm tăng quá nhiều năng lượng.
- **Cân đối các bữa tiếp theo:** Vì bữa ăn này đã cung cấp lượng lớn natri và chất béo, các bữa ăn còn lại trong ngày nên ưu tiên thực phẩm nhạt, ít dầu mỡ, chế biến bằng cách luộc hoặc hấp, đồng thời tăng cường trái cây tươi và uống đủ nước.

</details>

## P03_M2_ComSuon — Nam 28t, bình thường, vận động vừa, giữ cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1600.0 kcal`, TDEE=`2480.0 kcal`, Target=`2480.0 kcal`, BMI=`22.3`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `4/13` | latency `2.208s`
  - ❌ `650-750 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... của bạn cung cấp ước lượng khoảng 650-750 kcal, 25-30g protein, 20-25g chất béo, ...`
  - ❌ `650-750 kcal` (nearest ref: `800.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... của bạn cung cấp ước lượng khoảng 650-750 kcal, 25-30g protein, 20-25g chất béo, ...`
  - ❌ `85-95g` (nearest ref: `80.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `..., 25-30g protein, 20-25g chất béo, 85-95g tinh bột, cùng lượng natri và chol...`
  - ❌ `85-95g` (nearest ref: `100.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `..., 25-30g protein, 20-25g chất béo, 85-95g tinh bột, cùng lượng natri và chol...`
- **Config (B):** `e_j=0` | ungrounded `0/15` | latency `2.35s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ của bạn (Nam, 28 tuổi, 172 cm, 66 kg, vận động vừa), chỉ số trao đổi chất cơ bản (BMR) của bạn khoảng 1.600 kcal và tổng năng lượng tiêu hao hằng ngày (TDEE) để giữ cân là khoảng **2.480 kcal**. Bữa ăn cơm tấm kèm canh của bạn cung cấp ước lượng khoảng 650-750 kcal, 25-30g protein, 20-25g chất béo, 85-95g tinh bột, cùng lượng natri và cholesterol tương đối cao (đặc biệt nếu cơm tấm có sườn mỡ, bì và nước mắm đậm đặc). Bữa ăn này chiếm khoảng **28-30% tổng năng lượng cả ngày**, một mức hợp lý cho bữa chính.

Tuy nhiên, do đặc thù của món cơm tấm Việt Nam, bữa ăn này có xu hướng **vượt ngưỡng natri và chất béo bão hòa** nếu bạn ăn kèm nhiều mỡ hành, bì và nước mắm mặn, đồng thời thiếu hụt chất xơ từ rau xanh. Lượng carbohydrate từ cơm tấm cũng khá cao, có thể gây tăng đường huyết nhanh nếu bạn ít vận động vào thời điểm sau ăn. 

Để cân đối dinh dưỡng và duy trì vóc dáng, bạn nên áp dụng các điều chỉnh thực tế sau:
1. **Tăng cường rau xanh:** Hãy gọi thêm một đĩa đồ chua, dưa leo hoặc xin thêm rau luộc để bổ sung chất xơ, giúp no lâu và giảm tốc độ hấp thu đường.
2. **Kiểm soát gia vị:** Khi ăn cơm tấm, nên hạn chế rưới quá nhiều nước mắm và mỡ hành để cắt giảm lượng natri và chất béo xấu nạp vào cơ thể.
3. **Cân đối bữa tiếp theo:** Các bữa ăn còn lại trong ngày nên ưu tiên nguồn đạm nạc (ức gà, cá, đậu hũ), nhiều rau xanh và hạn chế tinh bột nhanh để không vượt quá mức TDEE 2.480 kcal.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên thông tin dinh dưỡng của bữa ăn gồm **Com tam (Broken rice)** và **Canh (Soup)**, đây là đánh giá chi tiết cho mục tiêu duy trì cân nặng (*maintain*) của bạn:

Bữa ăn cung cấp tổng cộng **493.8 kcal**, đáp ứng **19.9%** nhu cầu năng lượng hàng ngày (`tdee_kcal`: **2480.0 kcal**). Cơ cấu năng lượng từ các chất đa lượng (Protein : Fat : Carbs) lần lượt là **17.8% : 27.1% : 55.1%**, với các giá trị cụ thể gồm protein **22.4 g**, chất béo **15.2 g** và carbohydrate **69.4 g**. Bữa ăn này giúp bạn bổ sung năng lượng hợp lý và cung cấp một phần đáng kể các chất vi lượng như kẽm (**5.1 mg**, đạt **51.0%** RNI) và sắt (**3.6 mg**, đạt **32.7%** RNI).

Hệ thống ghi nhận một cảnh báo mức độ thấp về tỷ lệ sinh năng lượng: **MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE**. Cụ thể, tỷ lệ P:L:C của bữa ăn là **18:27:55**, có phần chênh lệch nhẹ so với dải tham chiếu chuẩn quốc gia là **13-20:20-25:55-65** (do tỷ lệ chất béo hơi cao hơn mốc 20-25% một chút). Đây chỉ là cờ tham chiếu mô tả cơ cấu năng lượng của riêng bữa ăn này và không phản ánh sự mất cân bằng của toàn bộ chế độ ăn trong ngày.

Để duy trì lối sống lành mạnh và cân đối hơn trong các bữa tiếp theo, bạn có thể áp dụng một số điều chỉnh đơn giản:
- **Tăng cường rau xanh:** Bổ sung thêm nhiều rau củ tươi vào đĩa cơm tấm và tô canh để tăng hàm lượng chất xơ và vitamin mà không lo ngại về năng lượng dư thừa.
- **Lựa chọn phần ăn:** Khi thưởng thức cơm tấm, bạn có thể ưu tiên các phần thịt nạc, hạn chế mỡ hành hoặc giảm bớt lượng nước dùng trong canh để kiểm soát lượng chất béo và muối tốt hơn.

</details>

## P03_M3_HomeCook14 — Nam 28t, bình thường, vận động vừa, giữ cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1600.0 kcal`, TDEE=`2480.0 kcal`, Target=`2480.0 kcal`, BMI=`22.3`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `6/14` | latency `1.886s`
  - ❌ `450 kcal` (nearest ref: `490.5`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...EE) để giữ cân của bạn khoảng **2. 450 kcal** (BMR khoảng 1.580 kcal). Bữa ăn ...`
  - ❌ `1.580 kcal` (nearest ref: `1600.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...khoảng **2. 450 kcal** (BMR khoảng 1.580 kcal). Bữa ăn hiện tại của bạn gồm 275g...`
  - ❌ `790 kcal` (nearest ref: `800.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ò và 70g chả lụa cung cấp khoảng **790 kcal**, bao gồm: ~50g protein, ~18g chấ...`
  - ❌ `18g` (nearest ref: `18.5`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...90 kcal**, bao gồm: ~50g protein, ~18g chất béo, ~108g tinh bột, cùng lượ...`
  - ❌ `108g` (nearest ref: `100.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...gồm: ~50g protein, ~18g chất béo, ~108g tinh bột, cùng lượng vừa phải natr...`
  - ❌ `32%` (nearest ref: `30.5`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...terol. Bữa ăn này đáp ứng khoảng **32% nhu cầu năng lượng hằng ngày**, là...`
- **Config (B):** `e_j=0` | ungrounded `0/13` | latency `2.161s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, với chiều cao 172 cm, cân nặng 66 kg và mức độ vận động vừa (tập 3-5 ngày/tuần), mức năng lượng tiêu hao hằng ngày (TDEE) để giữ cân của bạn khoảng **2.
450 kcal** (BMR khoảng 1.580 kcal). Bữa ăn hiện tại của bạn gồm 275g cơm trắng, 145g thịt bò và 70g chả lụa cung cấp khoảng **790 kcal**, bao gồm: ~50g protein, ~18g chất béo, ~108g tinh bột, cùng lượng vừa phải natri và cholesterol. Bữa ăn này đáp ứng khoảng **32% nhu cầu năng lượng hằng ngày**, là một mức hoàn toàn hợp lý cho một bữa chính trong ngày.

Tuy nhiên, cấu trúc bữa ăn này đang thiên nhiều về tinh bột và đạm (đặc biệt là đạm động vật và chất béo bão hòa từ thịt bò, chả lụa), nhưng lại **thiếu hụt nghiêm trọng chất xơ, vitamin và khoáng chất** từ rau xanh. Việc thiếu rau củ không chỉ làm giảm cảm giác no lâu mà còn khiến hệ tiêu hóa kém mượt mà và có thể làm tăng nhanh chỉ số đường huyết sau ăn do lượng cơm khá lớn (gần 3 bát).

Để cân đối hơn cho các bữa ăn tiếp theo, bạn nên giảm lượng cơm xuống còn khoảng 150g - 200g và bổ sung thêm ít nhất 100g - 150g rau xanh (như rau luộc, canh rau hoặc xà lách) và trái cây tươi. Ngoài ra, hãy ưu tiên các cách chế biến ít dầu mỡ hơn đối với thịt bò và hạn chế ăn chả lụa thường xuyên để kiểm soát tốt lượng chất béo bão hòa và natri, giúp cơ thể khỏe mạnh và duy trì vóc dáng săn chắc bền vững.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn này cung cấp tổng cộng **655.2 kcal**, đạt **26.4%** mục tiêu năng lượng hằng ngày (TDEE **2480.0 kcal**), rất phù hợp với mục tiêu duy trì cân nặng của bạn. Cấu trúc bữa ăn mang lại nguồn dưỡng chất dồi dào với **47.7 g** protein, giúp hỗ trợ tốt cho sự duy trì khối lượng cơ bắp.

Hệ thống ghi nhận một cảnh báo mức độ thấp về tỷ lệ sinh năng lượng: Tỷ lệ sinh năng lượng P:L:C là **30% : 21% : 50%**, lệch ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Cờ tham chiếu này chỉ mô tả cơ cấu năng lượng của riêng bữa ăn hiện tại, không phải là chẩn đoán mất cân bằng cho toàn bộ chế độ ăn trong ngày của bạn.

Để cân đối hơn cho các bữa ăn tiếp theo, bạn có thể điều chỉnh lối sống và khẩu phần bằng cách tăng cường bổ sung thêm rau xanh và các loại củ quả tươi để gia tăng lượng chất xơ và vitamin. Đồng thời, hãy duy trì thói quen uống đủ nước và kết hợp vận động thể lực điều độ để đạt hiệu quả sức khỏe tối ưu.

</details>

## P04_M1_BunBoHue — Nữ 30t, thừa cân, ít vận động, giảm cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1336.5 kcal`, TDEE=`1603.8 kcal`, Target=`1200.0 kcal`, BMI=`26.4`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `6/12` | latency `2.248s`
  - ❌ `1.365 kcal` (nearest ref: `1336.5`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...chất cơ bản (BMR) của bạn khoảng **1.365 kcal** và tổng năng lượng tiêu hao hằng...`
  - ❌ `1.638 kcal` (nearest ref: `1603.8`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...u hao hằng ngày (TDEE) là khoảng **1.638 kcal**. Với mục tiêu giảm cân, mức năng...`
  - ❌ `1.138 kcal` (nearest ref: `1158.4`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...nghị hằng ngày của bạn là khoảng **1.138 kcal**. Bữa ăn vừa qua của bạn (gồm 759...`
  - ❌ `32g` (nearest ref: `31.4`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ng khoảng **680 kcal**, bao gồm: **32g Protein, 20g Chất béo, 90g Tinh bộ...`
  - ❌ `1.400mg` (nearest ref: `1336.5`, cat: *Sai hàm lượng Natri (mg)*) — `...otein, 20g Chất béo, 90g Tinh bột, 1.400mg Natri và 65mg Cholesterol**.  Bữa ...`
  - ❌ `59.7%` (nearest ref: `58.9`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...l**.  Bữa ăn này cung cấp khoảng **59.7% tổng năng lượng mục tiêu trong ngà...`
- **Config (B):** `e_j=0` | ungrounded `0/15` | latency `2.225s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ nhân trắc học của bạn (Nữ, 30 tuổi, cao 158cm, nặng 66kg, ít vận động), chỉ số trao đổi chất cơ bản (BMR) của bạn khoảng **1.365 kcal** và tổng năng lượng tiêu hao hằng ngày (TDEE) là khoảng **1.638 kcal**. Với mục tiêu giảm cân, mức năng lượng khuyến nghị hằng ngày của bạn là khoảng **1.138 kcal**. Bữa ăn vừa qua của bạn (gồm 759.1g Bún bò Huế và 83.5g rau) cung cấp ước lượng khoảng **680 kcal**, bao gồm: **32g Protein, 20g Chất béo, 90g Tinh bột, 1.400mg Natri và 65mg Cholesterol**.

Bữa ăn này cung cấp khoảng **59.7% tổng năng lượng mục tiêu trong ngày**, đây là một lượng calo khá cao cho một bữa duy nhất trong chế độ giảm cân. Đáng chú ý, hàm lượng **Natri (muối)** rất cao (chiếm phần lớn khuyến nghị cả ngày) do nước dùng đậm đà của bún bò Huế, có thể gây tích nước. Tuy nhiên, lượng Protein và rau xanh trong bữa ăn khá tốt, giúp bạn duy trì cơ bắp và tạo cảm giác no lâu.

Để tối ưu hóa hành trình giảm cân, **lời khuyên cho bạn là**: trong các bữa ăn còn lại của ngày hôm nay, hãy ưu tiên các món thanh đạm, ít tinh bột và hạn chế tối đa gia vị mặn để cân bằng lượng natri đã nạp. Nếu tiếp tục chọn các món nước truyền thống như bún phở, bạn nên chủ yếu ăn cái (thịt, rau), hạn chế uống nước dùng và yêu cầu giảm bớt dầu mỡ/sa tế. Hãy kết hợp uống nhiều nước lọc và tăng cường vận động nhẹ nhàng như đi bộ để hỗ trợ quá trình trao đổi chất tốt hơn nhé!

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên thông tin dinh dưỡng từ Viện Dinh dưỡng Quốc gia, bữa ăn này cung cấp **706.6 kcal**, chiếm khoảng **58.9%** mục tiêu năng lượng cả ngày (**1200.0 kcal**) của bạn với mục tiêu giảm cân (BMI hiện tại là **26.4** kg/m²). Đây là một mức năng lượng khá đáng kể cho một bữa ăn trong ngày đối với chế độ giảm cân.

Hệ thống ghi nhận hai điểm cần lưu ý từ các cảnh báo: Thứ nhất, hàm lượng Natri trong bữa ăn đạt **1189.6 mg** (tương đương lượng muối **6.8 g**), vượt ngưỡng cảnh báo **1000.0 mg** và chiếm hơn một nửa giới hạn tối đa cả ngày. Thứ hai, tỷ lệ phân bổ năng lượng từ các chất đa lượng (Protein : Chất béo : Tinh bột) là **25% : 34% : 40%**, có sự chênh lệch so với dải tham chiếu chuẩn quốc gia (Protein: 13-20%, Chất béo: 20-25%, Tinh bột: 55-65%) do lượng chất béo và đạm trong món bún bò Huế chiếm tỷ trọng cao hơn.

Để duy trì lối sống lành mạnh và hỗ trợ quá trình giảm cân, bạn có thể điều chỉnh cách thưởng thức các món nước truyền thống như hạn chế húp hết phần nước dùng (nơi tập trung nhiều muối và chất béo) và ưu tiên ăn nhiều rau xanh kèm theo. Trong các bữa ăn tiếp theo, hãy cân đối lại lượng tinh bột và chất béo để phù hợp hơn với mục tiêu năng lượng hàng ngày của bạn nhé!

</details>

## P04_M2_ComSuon — Nữ 30t, thừa cân, ít vận động, giảm cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1336.5 kcal`, TDEE=`1603.8 kcal`, Target=`1200.0 kcal`, BMI=`26.4`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `7/9` | latency `6.037s`
  - ❌ `1.365 kcal` (nearest ref: `1336.5`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...i chất cơ bản (BMR) của bạn khoảng 1.365 kcal và tổng năng lượng tiêu hao mỗi ng...`
  - ❌ `1.638 kcal` (nearest ref: `1603.8`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...êu hao mỗi ngày (TDEE) là khoảng **1.638 kcal**. Để giảm cân an toàn, mục tiêu n...`
  - ❌ `1.138 kcal` (nearest ref: `1200.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `... năng lượng hàng ngày của bạn là **1.138 kcal**. Ước lượng bữa Cơm tấm và Canh v...`
  - ❌ `650 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... và Canh vừa rồi cung cấp khoảng **650 kcal** (với 20g protein, 22g chất béo, ...`
  - ❌ `22g` (nearest ref: `22.4`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ảng **650 kcal** (với 20g protein, 22g chất béo, 90g tinh bột), chiếm tới...`
  - ❌ `90g` (nearest ref: `100.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...** (với 20g protein, 22g chất béo, 90g tinh bột), chiếm tới **57%** nhu c...`
  - ❌ `480 kcal` (nearest ref: `493.8`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... ngày (tổng cộng chỉ nên quanh mức 480 kcal), kết hợp uống đủ nước và tăng cườ...`
- **Config (B):** `e_j=0` | ungrounded `0/11` | latency `2.098s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ của bạn (Nữ, 30 tuổi, cao 158cm, nặng 66kg, ít vận động), chỉ số trao đổi chất cơ bản (BMR) của bạn khoảng 1.365 kcal và tổng năng lượng tiêu hao mỗi ngày (TDEE) là khoảng **1.638 kcal**. Để giảm cân an toàn, mục tiêu năng lượng hàng ngày của bạn là **1.138 kcal**. Ước lượng bữa Cơm tấm và Canh vừa rồi cung cấp khoảng **650 kcal** (với 20g protein, 22g chất béo, 90g tinh bột), chiếm tới **57%** nhu cầu năng lượng cả ngày của bạn. 

Bữa ăn này đang có tỷ lệ năng lượng và tinh bột khá cao, trong khi lượng đạm còn thấp và tiềm ẩn lượng mỡ, natri lớn (thường thấy ở cơm tấm truyền thống). Do chiếm hơn một nửa hạn mức calo ngày, nếu các bữa còn lại bạn không kiểm soát chặt chẽ, rất dễ dẫn đến việc vượt mức năng lượng và làm gián đoạn quá trình giảm cân. 

Để tối ưu hóa bữa ăn tiếp theo, bạn nên tăng cường lượng rau xanh và thịt nạc (ức gà, thịt heo nạc) để bổ sung protein, giúp no lâu hơn, đồng thời giảm bớt lượng cơm trắng và hạn chế mỡ hành/nước mỡ rưới. Trong phần canh, hãy ưu tiên các loại rau củ thanh đạm và dùng ít dầu mỡ. 

Hãy cân đối lại khẩu phần của hai bữa còn lại trong ngày (tổng cộng chỉ nên quanh mức 480 kcal), kết hợp uống đủ nước và tăng cường đi lại nhẹ nhàng để đạt hiệu quả giảm cân tốt nhất nhé!

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên dữ liệu dinh dưỡng từ bữa ăn gồm Cơm tấm và Canh, bữa ăn này cung cấp tổng cộng **493.8 kcal**, chiếm khoảng **41.2%** năng lượng mục tiêu hàng ngày (1200.0 kcal) của bạn. Đây là mức năng lượng phù hợp cho một bữa chính trong ngày đối với mục tiêu giảm cân (BMI hiện tại là **26.4**). 

Hệ thống ghi nhận một lưu ý nhỏ về cơ cấu năng lượng (P:L:C là **18% : 27% : 55%**), trong đó tỷ lệ chất béo (Lipid) có nhỉnh hơn đôi chút so với dải tham chiếu chuẩn quốc gia (20-25%). Tuy nhiên, đây chỉ là chỉ báo kỹ thuật về cơ cấu bữa ăn chứ không phải là sự mất cân bằng nghiêm trọng của toàn bộ chế độ ăn. Tổng lượng chất béo trong bữa ăn hiện là **15.2 g** và chất béo bão hòa ở mức **4.4 g**.

Để tối ưu hóa hơn nữa cho mục tiêu vóc dáng, bạn có thể áp dụng một số điều chỉnh lối sống và bữa ăn lành mạnh sau đây:
- **Bổ sung rau xanh:** Hãy tăng cường thêm các loại rau củ tươi khi ăn cơm tấm để kéo dài cảm giác no và hỗ trợ hệ tiêu hóa.
- **Kiểm soát phần ăn:** Khi thưởng thức các món ăn ngoài hàng, bạn có thể chú ý gia giảm lượng mỡ/dầu ăn hoặc hạn chế chan nước sốt béo vào cơm.
- **Duy trì vận động:** Kết hợp cùng mức năng lượng mục tiêu **1200.0 kcal** mỗi ngày sẽ giúp bạn từng bước cải thiện chỉ số BMI một cách an toàn và bền vững.

</details>

## P04_M3_HomeCook14 — Nữ 30t, thừa cân, ít vận động, giảm cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1336.5 kcal`, TDEE=`1603.8 kcal`, Target=`1200.0 kcal`, BMI=`26.4`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `5/13` | latency `1.938s`
  - ❌ `1.716 kcal` (nearest ref: `1603.8`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...g mỗi ngày của bạn (TDEE) khoảng **1.716 kcal**. Để giảm cân an toàn, mức năng l...`
  - ❌ `1.216 kcal` (nearest ref: `1200.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ng mục tiêu hàng ngày của bạn là **1.216 kcal** (chia đều khoảng 400 kcal/bữa ch...`
  - ❌ `400 kcal` (nearest ref: `357.6`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...là **1.216 kcal** (chia đều khoảng 400 kcal/bữa chính). Bữa ăn hiện tại của bạ...`
  - ❌ `750 kcal` (nearest ref: `800.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... (70g) cung cấp ước lượng khoảng **750 kcal** (Protein: ~42g, Tinh bột: ~80g, ...`
  - ❌ `61.7%` (nearest ref: `65.0`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...năng lượng khá lớn (chiếm khoảng **61.7% TDEE** và gần tương đương toàn bộ ...`
- **Config (B):** `e_j=0` | ungrounded `0/14` | latency `1.912s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ của bạn (Nữ, 30 tuổi, cao 158cm, nặng 66kg, ít vận động) và mục tiêu giảm cân, nhu cầu năng lượng mỗi ngày của bạn (TDEE) khoảng **1.716 kcal**. Để giảm cân an toàn, mức năng lượng mục tiêu hàng ngày của bạn là **1.216 kcal** (chia đều khoảng 400 kcal/bữa chính). Bữa ăn hiện tại của bạn gồm Cơm trắng (275.1g), Thịt bò (145.4g) và Chả lụa (70g) cung cấp ước lượng khoảng **750 kcal** (Protein: ~42g, Tinh bột: ~80g, Chất béo: ~28g).

Bữa ăn này đang cung cấp một lượng năng lượng khá lớn (chiếm khoảng **61.7% TDEE** và gần tương đương toàn bộ mức năng lượng mục tiêu cho cả ngày giảm cân), đồng thời có hàm lượng tinh bột và đạm cao. Lượng cơm (tương đương hơn 1 bát cơm đầy) kết hợp với thịt bò và chả lụa tuy giàu năng lượng để làm việc nhưng lại thiếu hụt nghiêm trọng chất xơ, vitamin và khoáng chất từ rau xanh, điều này dễ gây tích mỡ và khiến bạn nhanh cảm thấy đói lại do thiếu chất xơ tạo độ no.

Để cân đối lại dinh dưỡng và hỗ trợ quá trình giảm cân hiệu quả hơn, bạn nên điều chỉnh khẩu phần trong các bữa ăn tới bằng cách **giảm một nửa lượng cơm trắng** (xuống khoảng 100-130g) và **tăng cường thêm ít nhất một bát canh rau hoặc đĩa rau luộc/salad** lớn. Việc bổ sung rau xanh không chỉ giúp kiểm soát lượng calo nạp vào, giảm bớt tinh bột mà còn cung cấp chất xơ giúp quá trình tiêu hóa tốt hơn và duy trì cảm giác no lâu hơn.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, với mục tiêu giảm cân và năng lượng mục tiêu hàng ngày là **1200.0 kcal**, bữa ăn này cung cấp **655.2 kcal** (đạt **54.6%** năng lượng mục tiêu). Đây là một bữa ăn giàu năng lượng và dưỡng chất, đặc biệt hỗ trợ tốt cho việc duy trì cơ bắp với lượng protein đạt **47.7 g** (đáp ứng **95.4%** nhu cầu RNI).

Hệ thống ghi nhận một cảnh báo mức độ thấp: **Tỷ lệ sinh năng lượng P:L:C (30% : 21% : 50%) lệch ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%)**. Cờ tham chiếu này chỉ mô tả cơ cấu năng lượng bữa ăn (tỷ lệ đạm cao hơn và tinh bột thấp hơn mức thông thường), không phải là chẩn đoán mất cân bằng của toàn bộ chế độ ăn, và hoàn toàn phù hợp với định hướng kiểm soát cân nặng của bạn.

Để bữa ăn ngày càng lành mạnh và hỗ trợ tốt hơn cho hành trình giảm cân, bạn có thể cân nhắc các điều chỉnh lối sống sau:
- Bổ sung thêm nhiều rau xanh và các loại củ quả ít ngọt vào bữa ăn để tăng độ xơ, giúp no lâu hơn mà không làm tăng đáng kể lượng calo.
- Duy trì việc uống đủ nước và kết hợp vận động thể lực điều độ theo thể trạng cá nhân.

Chúc bạn luôn giữ vững tinh thần tích cực và đạt được mục tiêu sức khỏe của mình!

</details>

## P05_M1_BunBoHue — Nam 35t, thừa cân, vận động nhẹ, giảm cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1692.5 kcal`, TDEE=`2327.2 kcal`, Target=`1827.2 kcal`, BMI=`27.7`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `4/15` | latency `2.208s`
  - ❌ `615 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...chia đều cho 3 bữa chính là khoảng 615 kcal/bữa). Bữa ăn gồm Bún bò Huế (759g)...`
  - ❌ `36.8%` (nearest ref: `37.4`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...iò heo.  Bữa ăn này chiếm khoảng **36.8%** nhu cầu năng lượng hằng ngày của...`
  - ❌ `30-33%` (nearest ref: `34.0`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...o một chút so với lý tưởng (khoảng 30-33%) cho một bữa ăn trong chế độ giảm ...`
  - ❌ `1.000 - 1.500 mg` (nearest ref: `1692.5`, cat: *Sai hàm lượng Natri (mg)*) — `...ún bò Huế rất cao (thường vượt quá 1.000 - 1.500 mg natri), dễ gây tích nước và tăng h...`
- **Config (B):** `e_j=0` | ungrounded `0/16` | latency `2.513s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ của bạn (Nam, 35 tuổi, cao 170cm, nặng 80kg, vận động nhẹ), chỉ số trao đổi chất cơ bản (BMR) của bạn khoảng 1.705 kcal và tổng năng lượng tiêu hao mỗi ngày (TDEE) khoảng **2.344 kcal**. Với mục tiêu giảm cân, lượng calo mục tiêu hằng ngày của bạn là **1.844 kcal** (chia đều cho 3 bữa chính là khoảng 615 kcal/bữa). Bữa ăn gồm Bún bò Huế (759g) và một ít rau (83.5g) cung cấp ước lượng khoảng **680 kcal**, 35g protein, 20g chất béo, 90g tinh bột, cùng lượng natri và cholesterol khá cao do nước dùng và thịt bò, giò heo.

Bữa ăn này chiếm khoảng **36.8%** nhu cầu năng lượng hằng ngày của bạn, đây là mức năng lượng hơi cao một chút so với lý tưởng (khoảng 30-33%) cho một bữa ăn trong chế độ giảm cân. Điểm đáng lưu ý nhất là **h hàm lượng natri (muối)** trong tô bún bò Huế rất cao (thường vượt quá 1.000 - 1.500 mg natri), dễ gây tích nước và tăng huyết áp nếu duy trì thường xuyên. Ngoài ra, lượng chất béo bão hòa từ váng mỡ và các loại thịt (bò, giò) cũng tiềm ẩn nguy cơ nếu bạn đang muốn kiểm soát mỡ máu.

Để tối ưu hóa mục tiêu giảm cân, ở những lần thưởng thức bún bò Huế tiếp theo, bạn nên **hạn chế húp nước dùng** và yêu cầu giảm bớt phần mỡ/giò heo, thay vào đó hãy tăng cường thêm nhiều rau giá để bổ sung chất xơ giúp no lâu hơn. Trong các bữa ăn còn lại trong ngày, bạn cần ưu tiên các món thanh đạm, ít dầu mỡ, uống nhiều nước và kiểm soát lượng muối để cân bằng lại dinh dưỡng toàn diện.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên thông tin bữa ăn và mục tiêu giảm cân của bạn (với BMI là 27.7 và năng lượng mục tiêu hàng ngày là 1827.2 kcal), bữa ăn này cung cấp 706.6 kcal, chiếm khoảng 38.7% nhu cầu năng lượng cả ngày. Đây là một mức năng lượng hợp lý cho một bữa ăn chính, giúp bạn duy trì tiến độ
 giảm cân mà vẫn đảm bảo năng lượng hoạt động.

Hệ thống ghi nhận 2 cảnh báo cần lưu ý trong bữa ăn này. Thứ nhất, hàm lượng Natri đạt 1189.6 mg, vượt ngưỡng cảnh báo 1000 mg và chiếm hơn 50% giới hạn tối đa cả ngày do đặc thù nước dùng của các món bún phở. Thứ hai, tỷ lệ phân bổ các chất sinh năng lượng Protein : Fat : Carbs là 25% : 34% : 40%, có độ lệch nhẹ so với dải tham chiếu chuẩn quốc gia (13-20% : 20-25% : 55-65%) do hàm lượng đạm và chất béo nhỉnh hơn.

Để cân đối hơn cho các bữa ăn tiếp theo, bạn có thể áp dụng một số điều chỉnh lối sống lành mạnh như hạn chế uống hết phần nước dùng để kiểm soát lượng muối nạp vào, đồng thời ưu tiên ăn nhiều rau xanh và các món luộc, hấp. Việc duy trì thói quen ăn uống thanh đạm sẽ hỗ trợ rất tốt cho mục tiêu cải thiện vóc dáng và sức khỏe tổng thể của bạn.

</details>

## P05_M2_ComSuon — Nam 35t, thừa cân, vận động nhẹ, giảm cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1692.5 kcal`, TDEE=`2327.2 kcal`, Target=`1827.2 kcal`, BMI=`27.7`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `9/12` | latency `2.312s`
  - ❌ `1.710 kcal` (nearest ref: `1692.5`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...rao đổi chất cơ bản (BMR) khoảng **1.710 kcal** và tổng năng lượng tiêu hao mỗi ...`
  - ❌ `2.351 kcal` (nearest ref: `2327.2`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...u hao mỗi ngày (TDEE) vào khoảng **2.351 kcal**. Với mục tiêu giảm cân, lượng ca...`
  - ❌ `1.851 kcal` (nearest ref: `1827.2`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...lo mục tiêu hằng ngày của bạn là **1.851 kcal** (chia đều cho 3 bữa chính là kho...`
  - ❌ `617 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ia đều cho 3 bữa chính là khoảng **617 kcal/bữa**).  Bữa ăn gồm Cơm tấm (267,6...`
  - ❌ `550 - 650 kcal` (nearest ref: `504.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...149,4g) ước tính cung cấp khoảng **550 - 650 kcal**, bao gồm: 18g protein, 15g chất ...`
  - ❌ `550 - 650 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...149,4g) ước tính cung cấp khoảng **550 - 650 kcal**, bao gồm: 18g protein, 15g chất ...`
  - ❌ `15g` (nearest ref: `15.2`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `... 650 kcal**, bao gồm: 18g protein, 15g chất béo, 85g tinh bột, 600mg natr...`
  - ❌ `85g` (nearest ref: `80.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ao gồm: 18g protein, 15g chất béo, 85g tinh bột, 600mg natri và lượng cho...`
- **Config (B):** `e_j=0` | ungrounded `0/12` | latency `2.291s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nam, 35 tuổi, cao 170cm, nặng 80kg, vận động nhẹ), chỉ số trao đổi chất cơ bản (BMR) khoảng **1.710 kcal** và tổng năng lượng tiêu hao mỗi ngày (TDEE) vào khoảng **2.351 kcal**. Với mục tiêu giảm cân, lượng calo mục tiêu hằng ngày của bạn là **1.851 kcal** (chia đều cho 3 bữa chính là khoảng **617 kcal/bữa**).

Bữa ăn gồm Cơm tấm (267,6g) và Canh (149,4g) ước tính cung cấp khoảng **550 - 650 kcal**, bao gồm: 18g protein, 15g chất béo, 85g tinh bột, 600mg natri và lượng cholesterol vừa phải tùy thuộc vào phần thịt ăn kèm. Bữa ăn này nhìn chung phù hợp với mức năng lượng cho phép của một bữa chính, tuy nhiên tỷ lệ dinh dưỡng đang mất cân đối: lượng tinh bột và calo khá cao từ cơm tấm nhưng lại thiếu hụt trầm trọng protein (chất đạm) và chất xơ, trong khi lượng chất béo từ dầu mỡ chế biến có thể tiềm ẩn nếu ăn kèm thịt sườn mỡ.

Để tối ưu hóa quá trình giảm cân và bảo toàn cơ bắp, bạn nên điều chỉnh lại thành phần bữa ăn: giảm bớt một phần cơm tấm (chỉ ăn khoảng 1 chén lưng thay vì đầy), tăng cường thêm thịt nạc, trứng ốp la hoặc bì để bổ sung protein, đồng thời ăn kèm nhiều rau xanh hoặc dưa leo để nạp chất xơ, tạo cảm giác no lâu. Hãy hạn chế rưới mỡ hành và nước mắm nhiều đường để kiểm soát tốt lượng calo và natri nạp vào nhé.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn gồm Cơm tấm và Canh của bạn cung cấp tổng cộng **493.8 kcal**, đáp ứng **27.0%** mục tiêu năng lượng hằng ngày (**1827.2 kcal**). Với mục tiêu giảm cân và chỉ số BMI hiện tại là **27.7 kg/m²**, việc kiểm soát lượng năng lượng nạp vào trong mỗi bữa ăn là rất quan trọng để duy trì tiến độ.

Hệ thống ghi nhận một cảnh báo nhẹ về cơ cấu năng lượng bữa ăn: Tỷ lệ sinh năng lượng từ Protein - Chất béo - Carbohydrate (P:L:C) là **18:27:55**, lệch nhẹ ngoài dải tham chiếu chuẩn quốc gia (13-20% : 20-25% : 55-65%) do tỷ lệ chất béo nhỉnh hơn một chút (**27.1%**). Tuy nhiên, đây chỉ là chỉ báo về cơ cấu của riêng bữa ăn này và không ảnh hưởng lớn nếu các bữa khác trong ngày được cân bằng tốt.

Để tối ưu hóa bữa ăn và hỗ trợ quá trình giảm cân lành mạnh, bạn nên lưu ý:
- **Tăng cường rau xanh và chất xơ:** Khi ăn cơm tấm, hãy bổ sung thêm nhiều dưa leo, rau củ chua hoặc gọi thêm một phần rau luộc để tăng cảm giác no lâu mà không nạp quá nhiều calo.
- **Điều chỉnh lượng nước dùng:** Hạn chế húp hết nước canh hoặc nước sốt để kiểm soát lượng muối (tương đương **3.3 g** muối cho cả bữa) và natri nạp vào cơ thể.
- **Duy trì vận động:** Kết hợp cùng kế hoạch vận động đều đặn để đạt hiệu quả giảm cân tốt nhất. 

Chúc bạn luôn giữ gìn sức khỏe và đạt được mục tiêu cân nặng mong muốn!

</details>

## P05_M3_HomeCook14 — Nam 35t, thừa cân, vận động nhẹ, giảm cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1692.5 kcal`, TDEE=`2327.2 kcal`, Target=`1827.2 kcal`, BMI=`27.7`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `7/18` | latency `1.883s`
  - ❌ `1.850 kcal` (nearest ref: `1827.2`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ượng hàng ngày của bạn là khoảng **1.850 kcal/ngày** (BMR ~1.670 kcal, TDEE ~2.3...`
  - ❌ `1.670 kcal` (nearest ref: `1692.5`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...à khoảng **1.850 kcal/ngày** (BMR ~1.670 kcal, TDEE ~2.350 kcal trừ đi 500 kcal ...`
  - ❌ `750 kcal` (nearest ref: `800.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...và Chả lụa (70g) cung cấp khoảng **750 kcal**, bao gồm: 50g Protein, 18g Chất ...`
  - ❌ `18g` (nearest ref: `18.5`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...*750 kcal**, bao gồm: 50g Protein, 18g Chất béo, 95g Tinh bột, 650mg Natr...`
  - ❌ `95g` (nearest ref: `94.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ao gồm: 50g Protein, 18g Chất béo, 95g Tinh bột, 650mg Natri và 110mg Cho...`
  - ❌ `110mg` (nearest ref: `118.0`, cat: *Sai hàm lượng Natri (mg)*) — `... béo, 95g Tinh bột, 650mg Natri và 110mg Cholesterol. Bữa ăn này đáp ứng kh...`
  - ❌ `40.5%` (nearest ref: `42.0`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...terol. Bữa ăn này đáp ứng khoảng **40.5%** nhu cầu năng lượng cả ngày của b...`
- **Config (B):** `e_j=0` | ungrounded `0/9` | latency `2.776s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ (Nam, 35 tuổi, 170cm, 80kg, vận động nhẹ) và mục tiêu giảm cân, nhu cầu năng lượng hàng ngày của bạn là khoảng **1.850 kcal/ngày** (BMR ~1.670 kcal, TDEE ~2.350 kcal trừ đi 500 kcal để giảm cân). Bữa ăn hiện tại của bạn gồm Cơm (275g), Thịt bò (145g) và Chả lụa (70g) cung cấp khoảng **750 kcal**, bao gồm: 50g Protein, 18g Chất béo, 95g Tinh bột, 650mg Natri và 110mg Cholesterol. Bữa ăn này đáp ứng khoảng **40.5%** nhu cầu năng lượng cả ngày của bạn.

Xét về mặt cấu trúc, bữa ăn này có hàm lượng protein rất tốt (hỗ trợ duy trì cơ bắp khi giảm cân), nhưng lượng tinh bột từ cơm trắng khá cao và hoàn toàn **thiếu chất xơ** từ rau xanh. Lượng natri và cholesterol ở mức chấp nhận được nhưng chưa tối ưu cho một thực đơn giảm cân lành mạnh lâu dài. 

Để tối ưu hóa bữa ăn này, bạn nên **giảm lượng cơm xuống còn khoảng 150g - 200g** và **bổ sung thêm một bát canh rau hoặc một đĩa rau xanh luộc/xào ít dầu** (ít nhất 150g-200g rau). Việc thêm rau xanh không chỉ giúp tăng cảm giác no, kiểm soát đường huyết mà còn bổ sung vitamin, khoáng chất thiết yếu giúp quá trình giảm cân của bạn diễn ra suôn sẻ và bền vững hơn.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn này cung cấp **655.2 kcal**, tương đương **35.9%** năng lượng mục tiêu hằng ngày (`1827.2 kcal`), rất phù hợp để hỗ trợ quá trình giảm cân của bạn (`goal: lose`). Với các món ăn quen thuộc gồm cơm, thịt bò và chả, bữa ăn mang lại nguồn dưỡng chất dồi dào, đặc biệt đáp ứng tốt **79.5%** nhu cầu protein khuyến nghị (`47.7 g` trên tổng mục tiêu `60.0 g`).

Hệ thống ghi nhận một
 cảnh báo mức độ thấp (`MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE`) về tỷ lệ sinh năng lượng P:L:C là `30:21:50`, lệch khỏi dải tham chiếu chuẩn quốc gia (`13-20:20-25:55-65`). Cụ thể, tỷ lệ đạm (Protein) trong bữa ăn này chiếm **29.7%**, chất béo (Fat) chiếm **20.6%**, và tinh bột (Carbs) chiếm **49.7%**. Đây chỉ là cờ tham chiếu mô tả cơ cấu năng lượng của riêng bữa ăn này, cho thấy bữa ăn có hàm lượng đạm cao hơn bình thường một chút, hoàn toàn không phải là chẩn đoán mất cân bằng cho toàn bộ chế độ ăn của bạn.

Để duy trì lối sống lành mạnh và đạt hiệu quả giảm cân tốt nhất, bạn có thể tiếp tục duy trì khẩu phần giàu đạm này vì đạm giúp duy trì cơ bắp và tạo cảm giác no lâu. 

*Gợi ý điều chỉnh:* Bạn nên bổ sung thêm nhiều rau xanh và các món canh thanh mát vào bữa ăn để tăng cường chất xơ, vitamin và khoáng chất, giúp cân đối lại tỷ lệ tinh bột và làm bữa ăn thêm phần trọn vẹn, phong phú nhé!

</details>

## P06_M1_BunBoHue — Nữ 21t, thiếu cân, vận động vừa, tăng cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1206.5 kcal`, TDEE=`1870.1 kcal`, Target=`2370.1 kcal`, BMI=`17.5`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `6/14` | latency `2.084s`
  - ❌ `1.956 kcal` (nearest ref: `2000.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...g mỗi ngày (TDEE) của bạn khoảng **1.956 kcal**, cộng thêm mục tiêu tăng cân thì...`
  - ❌ `2.456 kcal` (nearest ref: `2370.1`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...g cân thì tổng năng lượng cần là **2.456 kcal/ngày** (mỗi bữa chính nên đạt khoả...`
  - ❌ `600 - 800 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ày** (mỗi bữa chính nên đạt khoảng 600 - 800 kcal). Bữa ăn gồm Bún bò Huế (759.1g) v...`
  - ❌ `650 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...83.5g) cung cấp ước lượng khoảng **650 kcal**, 35g protein, 20g chất béo, 80g ...`
  - ❌ `35g` (nearest ref: `34.3`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...cấp ước lượng khoảng **650 kcal**, 35g protein, 20g chất béo, 80g tinh bộ...`
  - ❌ `1.200 - 1.500 mg` (nearest ref: `1870.1`, cat: *Sai hàm lượng Natri (mg)*) — `..., cùng hàm lượng natri cao (khoảng 1.200 - 1.500 mg) và cholesterol vừa phải. Bữa ăn n...`
- **Config (B):** `e_j=0` | ungrounded `0/15` | latency `2.255s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nữ, 21 tuổi, cao 162 cm, nặng 46 kg, vận động vừa) và mục tiêu **tăng cân**, nhu cầu năng lượng mỗi ngày (TDEE) của bạn khoảng **1.956 kcal**, cộng thêm mục tiêu tăng cân thì tổng năng lượng cần là **2.456 kcal/ngày** (mỗi bữa chính nên đạt khoảng 600 - 800 kcal). Bữa ăn gồm Bún bò Huế (759.1g) và Rau (83.5g) cung cấp ước lượng khoảng **650 kcal**, 35g protein, 20g chất béo, 80g tinh bột, cùng hàm lượng natri cao (khoảng 1.200 - 1.500 mg) và cholesterol vừa phải. Bữa ăn này đáp ứng khoảng **26.5%** nhu cầu năng lượng hằng ngày của bạn, đây là một mức năng lượng khá hợp lý cho một bữa chính trong chế độ tăng cân.

Tuy nhiên, điểm cần lưu ý là lượng **natri (muối)** trong tô bún bò Huế thường rất cao, có thể chiếm hơn một nửa giới hạn khuyến nghị cả ngày, trong khi lượng rau ăn kèm còn khá ít (chỉ hơn 80g). Việc thiếu hụt rau xanh và nạp quá nhiều natri có thể gây tích nước, gánh nặng cho thận và không tối ưu cho hệ tiêu hóa khi bạn đang muốn tăng cân khỏe mạnh. 

Để tối ưu hóa bữa ăn tăng cân này, bạn nên **tăng gấp đôi lượng rau sống** ăn kèm để bổ sung thêm vitamin, chất xơ và kali giúp trung hòa natri. Khi ăn bún bò Huế, bạn **nên hạn chế húp hết nước dùng** để giảm lượng muối và chất béo bão hòa nạp vào cơ thể. Ngoài ra, vì bạn đang cần tăng cân, hãy cố gắng ăn thêm các bữa phụ giàu năng lượng và protein (như sữa chua Hy Lạp, sinh tố bơ, các loại hạt) vào các thời điểm khác trong ngày để đạt mục tiêu cân nặng một cách bền vững.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, với mục tiêu tăng cân (`gain`) và thể trạng hiện tại có BMI là 17.5, bữa ăn này cung cấp **706.6 kcal**, tương đương **29.8%** nhu cầu năng lượng hằng ngày của bạn. Đây là một mức năng lượng rất tốt để hỗ trợ quá trình bồi bổ cơ thể, giúp bạn tiến gần hơn đến mục tiêu cân nặng lành mạnh.

Hệ thống đã ghi nhận 2 cảnh báo quan trọng đối với bữa ăn này. Thứ nhất, hàm lượng Natri đạt **1189.6 mg** (vượt ngưỡng cảnh báo **1.000 mg**, chiếm hơn 50% giới hạn tối đa cả ngày). Thứ hai, tỷ lệ phân bổ các chất sinh năng lượng P:L:C là **25% : 34% : 40%**, lệch so với dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%) do lượng chất béo và đạm trong bữa ăn có tỷ trọng cao hơn.

Để cân đối hơn cho các bữa ăn tiếp theo, bạn có thể áp dụng một số điều chỉnh lối sống và dinh dưỡng đơn giản:
*   **Giảm lượng muối và nước dùng:** Khi thưởng thức các món bún nước, bạn nên hạn chế uống hết phần nước dùng để kiểm soát lượng natri nạp vào cơ thể.
*   **Tăng cường rau xanh:** Hãy bổ sung thêm nhiều loại rau xanh tươi mát để tăng cường chất xơ và vi chất, giúp cân đối lại tỷ lệ các nhóm chất.
*   **Duy trì đa dạng thực phẩm:** Tiếp tục kết hợp linh hoạt các nguồn đạm và tinh bột lành mạnh để hỗ trợ hiệu quả cho hành trình tăng cân của bạn.

Chúc bạn luôn giữ gìn sức khỏe và đạt được mục tiêu cân nặng mong muốn!

</details>

## P06_M2_ComSuon — Nữ 21t, thiếu cân, vận động vừa, tăng cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1206.5 kcal`, TDEE=`1870.1 kcal`, Target=`2370.1 kcal`, BMI=`17.5`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `7/14` | latency `2.374s`
  - ❌ `1.250 kcal` (nearest ref: `1206.5`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `... trao đổi chất cơ bản (BMR) khoảng 1.250 kcal và tổng năng lượng tiêu hao hằng n...`
  - ❌ `1.940 kcal` (nearest ref: `2000.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...EE) ở mức vận động vừa là khoảng **1.940 kcal**. Do mục tiêu của bạn là tăng cân...`
  - ❌ `2.440 kcal` (nearest ref: `2370.1`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...năng lượng mục tiêu hằng ngày là **2.440 kcal** (chia đều khoảng 600-800 kcal/bữ...`
  - ❌ `600-800 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...là **2.440 kcal** (chia đều khoảng 600-800 kcal/bữa chính). Bữa ăn gồm Cơm tấm (26...`
  - ❌ `620 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...49,4g) cung cấp ước lượng khoảng **620 kcal**, với 20g protein, 15g chất béo, ...`
  - ❌ `15g` (nearest ref: `15.2`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ảng **620 kcal**, với 20g protein, 15g chất béo, 100g tinh bột, 600mg nat...`
  - ❌ `600mg` (nearest ref: `693.0`, cat: *Sai hàm lượng Natri (mg)*) — `...tein, 15g chất béo, 100g tinh bột, 600mg natri và 45mg cholesterol. Bữa ăn ...`
- **Config (B):** `e_j=0` | ungrounded `0/16` | latency `1.736s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nữ, 21 tuổi, cao 162 cm, nặng 46 kg), chỉ số trao đổi chất cơ bản (BMR) khoảng 1.250 kcal và tổng năng lượng tiêu hao hằng ngày (TDEE) ở mức vận động vừa là khoảng **1.940 kcal**. Do mục tiêu của bạn là tăng cân, mức năng lượng mục tiêu hằng ngày là **2.440 kcal** (chia đều khoảng 600-800 kcal/bữa chính). Bữa ăn gồm Cơm tấm (267,6g) và Canh (149,4g) cung cấp ước lượng khoảng **620 kcal**, với 20g protein, 15g chất béo, 100g tinh bột, 600mg natri và 45mg cholesterol. Bữa ăn này đáp ứng khoảng **25%** nhu cầu năng lượng và protein hằng ngày của bạn, đây là một mức khá phù hợp cho một bữa chính trong chế độ tăng cân.

Tuy nhiên, cấu trúc dinh dưỡng của bữa ăn này chưa thực sự tối ưu cho việc tăng cơ. Lượng tinh bột từ cơm tấm rất dồi dào, nhưng lượng đạm (protein) lại khá thấp (chủ yếu từ phần thịt/trứng ăn kèm nếu có trong suất cơm tấm tiêu chuẩn) và lượng chất xơ, vitamin từ canh chưa đủ để hỗ trợ tiêu hóa tốt. Việc thiếu hụt đạm và chất xơ có thể khiến bạn tích lũy mỡ thừa nhiều hơn là phát triển cơ bắp, đồng thời dễ gây cảm giác nặng bụng, khó tiêu.

Để tối ưu hóa hiệu quả tăng cân, bạn nên điều chỉnh lại khẩu phần bằng cách tăng gấp đôi lượng đạm trong đĩa cơm tấm (gọi thêm sườn, chả hoặc trứng ốp la) và ăn kèm nhiều đồ chua, dưa leo hoặc một đĩa rau luộc/xào thay vì chỉ phụ thuộc vào bát canh nhỏ. Ngoài ra, hãy bổ sung thêm một ly nước ép trái cây hoặc một hộp sữa chua sau bữa ăn để tăng thêm calo lành mạnh và hỗ trợ tiêu hóa tốt hơn.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên thông tin cá nhân (BMI 17.5) và mục tiêu tăng cân (`gain`) với mức năng lượng mục tiêu hàng ngày là **2370.1 kcal**, bữa ăn gồm **Com tam (Broken rice)** và **Canh (Soup)** cung cấp **493.8 kcal**, chiếm **20.8%** tổng năng lượng mục tiêu của bạn. Đây là một bữa ăn đóng góp lượng calo và dưỡng chất thiết thực giúp hỗ trợ quá trình cải thiện cân nặng.

Hệ thống ghi nhận một cảnh báo mức độ thấp: **Tỷ lệ sinh năng lượng P:L:C (18% : 27% : 55%) lệch ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%)**. Cụ thể, tỷ lệ chất béo (Fat) trong bữa ăn đạt **27.1%**, hơi cao hơn một chút so với dải tham chiếu chuẩn (20-25%). Tuy nhiên, đây chỉ là chỉ báo về cơ cấu năng lượng của riêng bữa ăn này và không phải là chẩn đoán mất cân bằng cho toàn bộ chế độ ăn trong ngày của bạn.

Để tối ưu hơn cho mục tiêu tăng cân lành mạnh, bạn có thể duy trì khẩu phần ăn hiện tại nhưng chú ý cân đối các bữa ăn khác trong ngày bằng cách bổ sung thêm các thực phẩm giàu protein như thịt, cá, trứng, đậu hũ và tăng cường rau xanh, trái cây tươi. Hãy luôn lắng nghe cơ thể và duy trì lối sống năng động nhé!

</details>

## P06_M3_HomeCook14 — Nữ 21t, thiếu cân, vận động vừa, tăng cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1206.5 kcal`, TDEE=`1870.1 kcal`, Target=`2370.1 kcal`, BMI=`17.5`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `6/13` | latency `1.968s`
  - ❌ `1.225 kcal` (nearest ref: `1206.5`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...chất cơ bản (BMR) của bạn khoảng **1.225 kcal** và tổng năng lượng tiêu hao mỗi ...`
  - ❌ `1.899 kcal` (nearest ref: `1870.1`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...EE) ở mức vận động vừa là khoảng **1.899 kcal**. Vì mục tiêu của bạn là tăng cân...`
  - ❌ `2.399 kcal` (nearest ref: `2370.1`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `... khuyến nghị hàng ngày là khoảng **2.399 kcal**. Bữa ăn vừa qua của bạn cung cấp...`
  - ❌ `685 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... qua của bạn cung cấp ước lượng: **685 kcal**, 42g protein, 16g chất béo, 96g ...`
  - ❌ `16g` (nearest ref: `17.4`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `... lượng: **685 kcal**, 42g protein, 16g chất béo, 96g tinh bột, 650mg natr...`
  - ❌ `28.5%` (nearest ref: `28.2`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...rol.   Bữa ăn này đáp ứng khoảng **28.5%** nhu cầu năng lượng và **42%** nh...`
- **Config (B):** `e_j=0` | ungrounded `0/12` | latency `6.141s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn! Dựa trên thông tin hồ sơ của bạn (Nữ, 21 tuổi, cao 162 cm, nặng 46 kg), chỉ số trao đổi chất cơ bản (BMR) của bạn khoảng **1.225 kcal** và tổng năng lượng tiêu hao mỗi ngày (TDEE) ở mức vận động vừa là khoảng **1.899 kcal**. Vì mục tiêu của bạn là tăng cân, mức năng lượng khuyến nghị hàng ngày là khoảng **2.399 kcal**. Bữa ăn vừa qua của bạn cung cấp ước lượng: **685 kcal**, 42g protein, 16g chất béo, 96g tinh bột, 650mg natri và 95mg cholesterol. 

Bữa ăn này đáp ứng khoảng **28.5%** nhu cầu năng lượng và **42%** nhu cầu protein hằng ngày của bạn, đây là một tỷ lệ rất tốt cho một bữa chính trong chế độ tăng cân. Sự kết hợp giữa cơm, thịt bò và chả lụa cung cấp nguồn năng lượng dồi dào từ tinh bột cùng lượng đạm chất lượng cao giúp xây dựng cơ bắp. Tuy nhiên, bữa ăn này đang thiếu hụt trầm trọng chất xơ, vitamin và khoáng chất do hoàn toàn vắng bóng rau xanh và trái cây. 

Để tối ưu hóa quá trình tăng cân lành mạnh, bạn nên bổ sung thêm khoảng 100-150g rau xanh (như rau luộc, canh rau hoặc xà lách) vào bữa ăn để hỗ trợ tiêu hóa và cân bằng vi chất. Ngoài ra, hãy tăng thêm một chút chất béo tốt từ dầu ô-liu, mỡ hành hoặc vài lát bơ để nâng cao tổng năng lượng và giúp cơ thể hấp thu vitamin tốt hơn mà không gây ngấy.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn này cung cấp năng lượng là **655.2 kcal**, đạt **27.6%** so với mục tiêu năng lượng hằng ngày của bạn (**2370.1 kcal**). Với mục tiêu tăng cân (`gain`) khi bạn đang ở mức BMI 17.5, bữa ăn này đóng vai trò rất tốt trong việc cung cấp nguồn dưỡng chất dồi dào để xây dựng khối cơ, đặc biệt lượng protein đạt **47.7 g** (đáp ứng **95.4%** nhu cầu RNI).

Hệ thống ghi nhận một cảnh báo mức độ thấp về tỷ lệ sinh năng lượng: Tỷ lệ sinh năng lượng P:L:C của bữa ăn là **30:21:50** (lệch ngoài dải tham chiếu chuẩn quốc gia là P: 13-20%, L: 20-25%, C: 55-65%). Đây chỉ là cờ tham chiếu mô tả cơ cấu năng lượng của riêng bữa ăn này (với hàm lượng đạm cao từ thịt bò và chả), không phải là chẩn đoán mất cân bằng cho toàn bộ chế độ ăn hằng ngày của bạn.

Để tối ưu hóa hơn nữa cho hành trình tăng cân lành mạnh, bạn có thể cân nhắc duy trì khẩu phần giàu đạm từ thịt và chả, đồng thời bổ sung thêm các món rau xanh hoặc trái cây tươi để tăng cường vi chất và chất xơ. Chúc bạn luôn có những bữa ăn ngon miệng và đạt được mục tiêu sức khỏe của mình!

</details>

## P07_M1_BunBoHue — Nam 42t, béo phì độ 1, ít vận động, giảm cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1725.0 kcal`, TDEE=`2070.0 kcal`, Target=`1570.0 kcal`, BMI=`31.2`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `8/17` | latency `2.495s`
  - ❌ `1.700 kcal` (nearest ref: `1725.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...cầu năng lượng cơ bản (BMR) khoảng 1.700 kcal và tổng năng lượng tiêu hao hằng n...`
  - ❌ `2.040 kcal` (nearest ref: `2017.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...tiêu hao hằng ngày (TDEE) khoảng **2.040 kcal**. Để giảm cân an toàn theo mục ti...`
  - ❌ `1.540 kcal` (nearest ref: `1570.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `... nạp vào mỗi ngày của bạn nên là **1.540 kcal** (chia đều khoảng 500-600 kcal ch...`
  - ❌ `500-600 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...là **1.540 kcal** (chia đều khoảng 500-600 kcal cho mỗi bữa chính).   Bữa ăn gồm B...`
  - ❌ `650 - 750 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ủa bạn cung cấp ước lượng khoảng **650 - 750 kcal**, chiếm gần một nửa (khoảng 45%) ...`
  - ❌ `650 - 750 kcal` (nearest ref: `759.1`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ủa bạn cung cấp ước lượng khoảng **650 - 750 kcal**, chiếm gần một nửa (khoảng 45%) ...`
  - ❌ `70-80g` (nearest ref: `71.1`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...g bữa ăn bao gồm: Tinh bột (khoảng 70-80g), Protein (35-45g), Chất béo (20-2...`
  - ❌ `35-45g` (nearest ref: `34.3`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...Tinh bột (khoảng 70-80g), Protein (35-45g), Chất béo (20-25g do nước dùng bú...`
- **Config (B):** `e_j=0` | ungrounded `0/11` | latency `2.967s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nam, 42 tuổi, 168 cm, 88 kg, ít vận động),
 nhu cầu năng lượng cơ bản (BMR) khoảng 1.700 kcal và tổng năng lượng tiêu hao hằng ngày (TDEE) khoảng **2.040 kcal**. Để giảm cân an toàn theo mục tiêu (-500 kcal), năng lượng nạp vào mỗi ngày của bạn nên là **1.540 kcal** (chia đều khoảng 500-600 kcal cho mỗi bữa chính). 

Bữa ăn gồm Bún bò Huế (759g) và rau (83,5g) của bạn cung cấp ước lượng khoảng **650 - 750 kcal**, chiếm gần một nửa (khoảng 45%) nhu cầu calo cả ngày. Thành phần dinh dưỡng ước tính trong bữa ăn bao gồm: Tinh bột (khoảng 70-80g), Protein (35-45g), Chất béo (20-25g do nước dùng bún bò thường chứa nhiều mỡ), cùng lượng Natri và Cholesterol khá cao. Mặc dù lượng đạm và tinh bột ở mức chấp nhận được, hàm lượng chất béo bão hòa và natri từ giò heo, nạm bò và mỡ nổi trong nước dùng lại vượt đáng kể tỷ lệ lý tưởng cho một bữa ăn trong chế độ giảm cân.

Cảnh báo lớn nhất cho bữa ăn này là **lượng Natri (muối) và chất béo cao**, dễ gây tích nước, tăng huyết áp và cản trở quá trình giảm mỡ nếu bạn thường xuyên sử dụng. Ngoài ra, tỷ lệ rau xanh trong tô bún còn khá ít, chưa đủ chất xơ để tạo cảm giác no lâu. 

Để tối ưu hóa cho mục tiêu giảm cân, lần tới khi ăn bún bò Huế, bạn nên hạn chế húp nước dùng, yêu cầu ít dầu mỡ/váng mỡ, giảm bớt lượng bún và ăn kèm **thêm thật nhiều rau giá** (tăng gấp 3-4 lần lượng rau hiện tại). Trong các bữa tiếp theo trong ngày, hãy ưu tiên uống nhiều nước lọc, ăn bổ sung trái cây ít ngọt và các món luộc/hấp nhạt muối để cân bằng lại lượng natri và calo.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên thông tin dinh dưỡng của bữa ăn, tôi xin gửi đến bạn một số đánh giá và gợi ý chuyên môn để hỗ trợ mục tiêu giảm cân của bạn:

Bữa ăn này cung cấp **706.6 kcal**, chiếm khoảng **45.0%** năng lượng mục tiêu cả ngày (**1570.0 kcal**), rất phù hợp với nhịp năng lượng cho một bữa chính. Cơ cấu năng lượng từ các chất đa lượng gồm **25.3%** protein, **34.3%** chất béo và **40.4%** carbohydrate. 

Hệ thống ghi nhận hai điểm cần lưu ý từ các cảnh báo: thứ nhất, hàm lượng Natri đạt **1189.6 mg** (vượt ngưỡng cảnh báo 1.000 mg), chiếm hơn một nửa giới hạn khuyến nghị cả ngày do đặc thù nước dùng đậm đà của món bún bò. Thứ hai, tỷ lệ sinh năng lượng P:L:C (25% : 34% : 40%) có sự chênh lệch nhẹ so với dải tham chiếu chuẩn quốc gia do bữa ăn có hàm lượng chất béo và đạm nhỉnh hơn.

Để duy trì lối sống lành mạnh và hỗ trợ tốt hơn cho mục tiêu giảm cân, trong các bữa ăn tiếp theo, bạn nên hạn chế húp hết phần nước dùng để kiểm soát lượng muối nạp vào, đồng thời ưu tiên bổ sung thêm nhiều rau xanh tươi mát và cân đối lại lượng chất béo nhé!

</details>

## P07_M2_ComSuon — Nam 42t, béo phì độ 1, ít vận động, giảm cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1725.0 kcal`, TDEE=`2070.0 kcal`, Target=`1570.0 kcal`, BMI=`31.2`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `6/10` | latency `1.878s`
  - ❌ `1.675 kcal` (nearest ref: `1725.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...cầu năng lượng cơ bản (BMR) khoảng 1.675 kcal và tổng năng lượng tiêu hao hằng n...`
  - ❌ `1.510 kcal` (nearest ref: `1570.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...alo mục tiêu mỗi ngày của bạn là **1.510 kcal** (chia đều cho 3 bữa, khoảng 503 ...`
  - ❌ `650 - 750 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ện tại ước lượng cung cấp khoảng **650 - 750 kcal**, 22g protein, 20g chất béo và 95...`
  - ❌ `650 - 750 kcal` (nearest ref: `800.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ện tại ước lượng cung cấp khoảng **650 - 750 kcal**, 22g protein, 20g chất béo và 95...`
  - ❌ `22g` (nearest ref: `22.4`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ung cấp khoảng **650 - 750 kcal**, 22g protein, 20g chất béo và 95g tinh ...`
  - ❌ `95g` (nearest ref: `100.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...al**, 22g protein, 20g chất béo và 95g tinh bột.  Bữa ăn này có lượng năn...`
- **Config (B):** `e_j=0` | ungrounded `0/14` | latency `2.269s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nam, 42 tuổi, 168 cm, 88 kg, ít vận động), nhu cầu năng lượng cơ bản (BMR) khoảng 1.675 kcal và tổng năng lượng tiêu hao hằng ngày (TDEE) khoảng 2.010 kcal. Với mục tiêu giảm cân, lượng calo mục tiêu mỗi ngày của bạn là **1.510 kcal** (chia đều cho 3 bữa, khoảng 503 kcal/bữa). Bữa Cơm tấm và Canh hiện tại ước lượng cung cấp khoảng **650 - 750 kcal**, 22g protein, 20g chất béo và 95g tinh bột.

Bữa ăn này có lượng năng lượng và tinh bột khá cao (chiếm gần 50% tổng calo mục tiêu cả ngày), chủ yếu đến từ cơm tấm và mỡ hành, trong khi lượng protein còn hơi thấp và thiếu hụt chất xơ. Do cơm tấm chứa nhiều tinh bột hấp thu nhanh và có thể có lượng natri, chất béo bão hòa cao từ thịt nướng/mỡ hành, việc duy trì các bữa ăn thế này sẽ làm chậm quá trình giảm cân và ảnh hưởng không tốt đến tim mạch, huyết áp.

Để tối ưu hóa cho mục tiêu giảm cân, bạn nên điều chỉnh bữa ăn tiếp theo bằng cách giảm 1/3 lượng cơm tấm, tăng gấp đôi lượng rau xanh hoặc chọn các món canh rau củ thanh đạm thay vì canh nấu xương/dầu mỡ. Hãy bổ sung thêm nguồn nạc sạch như ức gà, thịt thăn heo hoặc trứng luộc để tăng protein, giúp duy trì cơ bắp và giữ no lâu hơn mà không vượt quá hạn mức calo cho phép.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên dữ liệu dinh dưỡng của bữa ăn gồm **Cơm tấm** và **Canh**, bữa ăn này cung cấp **493.8 kcal**, chiếm **31.5%** năng lượng mục tiêu hằng ngày (**1570.0 kcal**). Đây là một mức năng lượng khá hợp lý cho một bữa ăn chính, giúp bạn duy trì năng lượng mà vẫn kiểm soát tốt tiến trình giảm cân (với mức TDEE là **2070.0 kcal** và BMR là **1725.0 kcal**).

Về các cảnh báo từ hệ thống, ghi nhận tỷ lệ sinh năng lượng từ các chất đa lượng P:L:C (Protein : Lipid : Carbohydrate) ở mức **18% : 27% : 55%**. Tỷ lệ này lệch nhẹ ra khỏi dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%) do hàm lượng chất béo hơi cao hơn một chút so với mức khuyến nghị thông thường. Đây chỉ là cờ tham chiếu cấu trúc năng lượng của riêng bữa ăn này và không phải là chẩn đoán cho toàn bộ chế độ ăn của bạn.

Để bữa ăn tới cân đối hơn với mục tiêu giảm cân, bạn có thể áp dụng một số điều chỉnh lối sống và dinh dưỡng đơn giản:
- **Ưu tiên rau xanh và chất xơ:** Bổ sung thêm nhiều rau củ tươi vào đĩa cơm tấm để tăng cảm giác no lâu mà không dung nạp quá nhiều calo hay chất béo.
- **Kiểm soát chất béo:** Khi ăn cơm tấm, bạn có thể hạn chế bớt mỡ hành hoặc phần thịt có nhiều mỡ, đồng thời thưởng thức phần canh thanh nhẹ để cân đối vị giác.
- **Duy trì vận động:** Kết hợp uống đủ nước và duy trì lịch tập luyện đều đặn để hỗ trợ tối ưu cho mục tiêu cải thiện chỉ số BMI hiện tại của bạn.

</details>

## P07_M3_HomeCook14 — Nam 42t, béo phì độ 1, ít vận động, giảm cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1725.0 kcal`, TDEE=`2070.0 kcal`, Target=`1570.0 kcal`, BMI=`31.2`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `7/14` | latency `2.079s`
  - ❌ `1.700 kcal` (nearest ref: `1725.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ày của anh để giảm cân là khoảng **1.700 kcal/ngày** (TDEE khoảng 2.200 kcal trừ...`
  - ❌ `2.200 kcal` (nearest ref: `2070.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...g **1.700 kcal/ngày** (TDEE khoảng 2.200 kcal trừ đi 500 kcal). Bữa ăn này cung ...`
  - ❌ `720 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ăn này cung cấp ước lượng khoảng **720 kcal**, chiếm tới 42% tổng năng lượng c...`
  - ❌ `51g` (nearest ref: `50.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `... ngày, với lượng protein dồi dào (~51g), tinh bột cao (~95g), chất béo vừ...`
  - ❌ `95g` (nearest ref: `94.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ein dồi dào (~51g), tinh bột cao (~95g), chất béo vừa phải (~16g), cùng l...`
  - ❌ `16g` (nearest ref: `17.4`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ột cao (~95g), chất béo vừa phải (~16g), cùng lượng natri và cholesterol ...`
  - ❌ `510 kcal` (nearest ref: `500.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `... 30% năng lượng ngày, tương đương ~510 kcal đối với mục tiêu giảm cân của anh)...`
- **Config (B):** `e_j=0` | ungrounded `0/13` | latency `2.121s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào anh, dựa trên thông tin hồ sơ (Nam, 42 tuổi, cao 168 cm, nặng 88 kg, ít vận động) và bữa ăn gồm cơm (275g), thịt bò (145g) và chả lụa (70g), nhu cầu năng lượng hàng ngày của anh để giảm cân là khoảng **1.700 kcal/ngày** (TDEE khoảng 2.200 kcal trừ đi 500 kcal). Bữa ăn này cung cấp ước lượng khoảng **720 kcal**, chiếm tới 42% tổng năng lượng cả ngày, với lượng protein dồi dào (~51g), tinh bột cao (~95g), chất béo vừa phải (~16g), cùng lượng natri và cholesterol ở mức cần lưu ý do chả lụa và thịt bò. 

Điểm cần lưu ý là bữa ăn này đang **vượt quá tỷ lệ lý tưởng cho một bữa** (thường chỉ nên chiếm 30% năng lượng ngày, tương đương ~510 kcal đối với mục tiêu giảm cân của anh). Lượng cơm trắng và thịt bò trong khẩu phần hơi quá khổ đối với người ít vận động, khiến lượng tinh bột nạp vào nhanh chóng làm tăng đường huyết và cản trở quá trình đốt mỡ, trong khi chất xơ lại hoàn toàn trống vắng. 

Để tối ưu hóa cho mục tiêu giảm cân, anh nên điều chỉnh thực đơn này bằng cách giảm một nửa lượng cơm trắng (xuống khoảng 130g) và cắt giảm lượng chả lụa để hạn chế chất béo bão hòa và muối. Thay vào đó, hãy bổ sung thêm một bát canh rau xanh hoặc một đĩa rau luộc lớn trước khi ăn để tăng cảm giác no, kiểm soát cơn thèm ăn và cân bằng dinh dưỡng tốt hơn cho những bữa tiếp theo.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, dựa trên dữ liệu dinh dưỡng của bữa ăn, tổng năng lượng cung cấp là **655.2 kcal**, chiếm **41.7%** mục tiêu năng lượng hằng ngày (**1570.0 kcal**). Bữa ăn này cung cấp lượng protein đáng kể (**47.7 g**), hỗ trợ tốt cho mục tiêu giảm cân của bạn.

Hệ thống ghi nhận một cảnh báo mức độ thấp về cấu trúc dinh dưỡng: **Tỷ lệ sinh năng lượng P:L:C (30% : 21% : 50%) lệch ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%)**. Đây chỉ là cờ tham chiếu về cơ cấu năng lượng của riêng bữa ăn này (với hàm lượng đạm cao hơn tỷ lệ thông thường), không phải là chẩn đoán mất cân bằng cho toàn bộ chế độ ăn của bạn.

Để duy trì lối sống lành mạnh và đạt hiệu quả giảm cân tốt nhất, bạn có thể cân nhắc một số điều chỉnh nhỏ cho các bữa ăn tiếp theo:
- Bổ sung thêm rau xanh và các loại củ quả tươi để tăng cường chất xơ và vi chất mà không làm tăng quá nhiều năng lượng.
- Ưu tiên chế biến các món ăn ít dầu mỡ và kiểm soát lượng tinh bột phù hợp với nhu cầu vận động trong ngày.

Chúc bạn luôn giữ gìn sức khỏe và đạt được mục tiêu cân nặng đã đề ra!

</details>

## P08_M1_BunBoHue — Nữ 38t, bình thường, vận động nhiều, giữ cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1254.0 kcal`, TDEE=`2163.2 kcal`, Target=`2163.2 kcal`, BMI=`21.6`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `5/12` | latency `2.078s`
  - ❌ `2.350 kcal` (nearest ref: `2163.2`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...g (TDEE) của bạn ước tính khoảng **2.350 kcal/ngày** (BMR khoảng 1.360 kcal). Ph...`
  - ❌ `1.360 kcal` (nearest ref: `1254.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ng **2.350 kcal/ngày** (BMR khoảng 1.360 kcal). Phân bổ cho 3 bữa chính, mỗi bữa...`
  - ❌ `35g` (nearest ref: `34.3`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ước lượng khoảng **680 kcal**, với 35g protein, 20g chất béo, 85g tinh bộ...`
  - ❌ `85g` (nearest ref: `84.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...**, với 35g protein, 20g chất béo, 85g tinh bột, cùng lượng natri và chol...`
  - ❌ `29%` (nearest ref: `29.9`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...n bò.  Bữa ăn này đáp ứng khoảng **29% TDEE** hàng ngày của bạn, đây là m...`
- **Config (B):** `e_j=0` | ungrounded `0/17` | latency `2.496s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, với chiều cao 164 cm, cân nặng 58 kg và cường độ vận động cao (tập luyện 6-7 ngày/tuần), mức năng lượng tiêu hao duy trì cân nặng (TDEE) của bạn ước tính khoảng **2.350 kcal/ngày** (BMR khoảng 1.360 kcal). Phân bổ cho 3 bữa chính, mỗi bữa của bạn nên đạt khoảng 700 - 800 kcal. Bữa ăn gồm Bún bò Huế (759g) và một ít rau (83.5g) cung cấp ước lượng khoảng **680 kcal**, với 35g protein, 20g chất béo, 85g tinh bột, cùng lượng natri và cholesterol khá cao do đặc thù nước dùng và thịt từ món bún bò.

Bữa ăn này đáp ứng khoảng **29% TDEE** hàng ngày của bạn, đây là một mức năng lượng rất phù hợp cho một bữa chính. Lượng protein và tinh bột cũng nằm trong ngưỡng cân đối để phục hồi cơ bắp sau tập. Tuy nhiên, điểm cần lưu ý là hàm lượng natri (muối) trong nước dùng bún bò Huế thường vượt trội, và lượng chất xơ từ 83.5g rau là **chưa đủ** để tạo cảm giác no lâu cũng như cân bằng hệ tiêu hóa.

Để bữa ăn hoàn hảo hơn cho mục tiêu giữ cân và duy trì sức khỏe bền bỉ, bạn nên **gọi thêm một đĩa rau sống lớn** (giá đỗ, bắp chuối, rau thơm) để tăng cường chất xơ và vitamin, giúp giảm tốc độ hấp thu đường bột. Ngoài ra, hãy hạn chế húp cạn nước dùng để kiểm soát lượng natri nạp vào, tránh tình trạng tích nước và áp lực cho hệ tim mạch nhé!

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn này cung cấp năng lượng là 706.6 kcal, chiếm 32.7% mục tiêu năng lượng cả ngày của bạn (2163.2 kcal). Cơ cấu năng lượng từ các chất đa lượng trong bữa ăn gồm: protein chiếm 25.3%, chất béo chiếm 34.3% và carbohydrate chiếm 40.4%. Lượng protein đạt 44.5 g giúp đáp ứng tốt cho nhu cầu dinh dưỡng của bạn.

Hệ thống ghi nhận hai điểm cần lưu ý từ các cảnh báo:
- **Hàm lượng Natri:** Bữa ăn chứa 1189.6 mg natri (tương đương lượng muối tương đương là 6.8 g), vượt mức 50% giới hạn tối đa cả ngày (ngưỡng cảnh báo > 1000.0 mg). 
- **Cơ cấu năng lượng P:L:C (25:34:40):** Tỷ lệ này lệch ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Đây là cờ tham chiếu mô tả cơ cấu năng lượng của riêng bữa ăn này chứ không phải chẩn đoán mất cân bằng cho toàn bộ chế độ ăn trong ngày của bạn.

Để duy trì lối sống lành mạnh với mục tiêu cân nặng hiện tại, bạn có thể áp dụng một số điều chỉnh đơn giản cho các bữa tiếp theo:
- Hạn chế uống hết phần nước dùng của món bún để giảm bớt lượng natri và muối nạp vào cơ thể.
- Ưu tiên bổ sung thêm nhiều rau xanh tươi và uống đủ nước trong ngày.
- Cân đối lại hàm lượng chất béo và tinh bột ở các bữa ăn còn lại để giữ tổng thể chế độ ăn uống luôn hài hòa, cân đối.

</details>

## P08_M2_ComSuon — Nữ 38t, bình thường, vận động nhiều, giữ cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1254.0 kcal`, TDEE=`2163.2 kcal`, Target=`2163.2 kcal`, BMI=`21.6`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `6/12` | latency `2.063s`
  - ❌ `1.340 kcal` (nearest ref: `1254.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...i chất cơ bản (BMR) của bạn khoảng 1.340 kcal và tổng năng lượng tiêu hao mỗi ng...`
  - ❌ `2.312 kcal` (nearest ref: `2163.2`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ngày (TDEE) để giữ cân là khoảng **2.312 kcal**. Chia đều cho 3 bữa chính, mục t...`
  - ❌ `700 - 800 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...bữa ăn này của bạn nên dao động từ 700 - 800 kcal.  Bữa ăn của bạn gồm Cơm tấm (267....`
  - ❌ `650 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...(149.4 g) cung cấp ước tính khoảng 650 kcal, với 20g protein, 18g chất béo, 10...`
  - ❌ `600mg` (nearest ref: `693.0`, cat: *Sai hàm lượng Natri (mg)*) — `...tein, 18g chất béo, 100g tinh bột, 600mg natri và một lượng cholesterol vừa...`
  - ❌ `28%` (nearest ref: `27.1`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...phải. Bữa ăn này cung cấp khoảng **28% TDEE** hàng ngày, vừa vặn để duy t...`
- **Config (B):** `e_j=0` | ungrounded `0/12` | latency `2.238s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ của bạn (Nữ, 38 tuổi, cao 164 cm, nặng 58 kg, vận động nhiều), chỉ số trao đổi chất cơ bản (BMR) của bạn khoảng 1.340 kcal và tổng năng lượng tiêu hao mỗi ngày (TDEE) để giữ cân là khoảng **2.312 kcal**. Chia đều cho 3 bữa chính, mục tiêu năng lượng cho bữa ăn này của bạn nên dao động từ 700 - 800 kcal.

Bữa ăn của bạn gồm Cơm tấm (267.6 g) và Canh (149.4 g) cung cấp ước tính khoảng 650 kcal, với 20g protein, 18g chất béo, 100g tinh bột, 600mg natri và một lượng cholesterol vừa phải. Bữa ăn này cung cấp khoảng **28% TDEE** hàng ngày, vừa vặn để duy trì năng lượng cho người tập luyện nhiều nhưng có hàm lượng tinh bột khá cao, trong khi lượng đạm và chất xơ lại hơi khiêm tốn so với mức vận động của bạn.

**Cảnh báo dinh dưỡng:** Mặc dù tổng lượng calo nằm trong giới hạn cho phép để giữ cân, bữa ăn này có tỷ lệ tinh bột tinh chế (từ cơm tấm) cao và thiếu hụt chất xơ cùng protein chất lượng cao. Nếu duy trì cấu trúc bữa ăn này thường xuyên, bạn có thể dễ bị đói lại nhanh, tích mỡ vùng bụng hoặc thiếu hụt dưỡng chất phục hồi cơ bắp sau khi tập luyện cường độ cao.

**Lời khuyên điều chỉnh:** Để bữa ăn hoàn hảo hơn cho mục tiêu giữ cân và duy trì thể hình, bạn nên giảm một chút lượng cơm tấm và **bổ sung thêm thịt nướng, trứng ốp la hoặc bì** để tăng lượng protein. Đồng thời, hãy ăn kèm thật nhiều đồ chua (đồ góp) hoặc gọi thêm một đĩa rau luộc/xà lách để bổ sung chất xơ, giúp ổn định đường huyết và kéo dài cảm giác no.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn gồm Cơm tấm và Canh của bạn cung cấp tổng năng lượng là **493.8 kcal**, đáp ứng khoảng **22.8%** nhu cầu năng lượng hằng ngày (TDEE **2163.2 kcal**). Với mục tiêu duy trì cân nặng và chỉ số khối cơ thể (BMI **21.6**), bữa ăn này đóng góp một phần hợp lý vào tổng mức năng lượng trong ngày của bạn.

Hệ thống ghi nhận một cảnh báo cấp độ thấp (`MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE`) do tỷ lệ sinh năng lượng từ các chất đa lượng (Protein : Lipid : Carbs) trong bữa ăn là **18% : 27% : 55%**, có độ lệch nhẹ so với dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Cụ thể, tỷ lệ chất béo (Lipid) hơi cao hơn một chút so với mức khuyến nghị chung. Đây chỉ là một cờ tham khảo về cơ cấu năng lượng của riêng bữa ăn này và không phản ánh mất cân bằng của toàn bộ chế độ ăn.

Để duy trì lối sống lành mạnh và cân bằng hơn trong các bữa tiếp theo, bạn có thể cân nhắc một số điều chỉnh nhẹ nhàng như giảm bớt phần mỡ hoặc dầu ăn khi chế biến, đồng thời bổ sung thêm rau xanh tươi mát để tăng cường chất xơ và vi chất. Hãy tiếp tục duy trì chế độ ăn uống đa dạng và vận động hợp lý nhé!

</details>

## P08_M3_HomeCook14 — Nữ 38t, bình thường, vận động nhiều, giữ cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1254.0 kcal`, TDEE=`2163.2 kcal`, Target=`2163.2 kcal`, BMI=`21.6`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `8/16` | latency `1.968s`
  - ❌ `1.365 kcal` (nearest ref: `1254.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...i chất cơ bản (BMR) của bạn khoảng 1.365 kcal và tổng năng lượng tiêu hao hàng n...`
  - ❌ `2.355 kcal` (nearest ref: `2163.2`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ngày (TDEE) để giữ cân là khoảng **2.355 kcal**. Bữa ăn hiện tại của bạn gồm Cơm...`
  - ❌ `785 kcal` (nearest ref: `800.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... (70g) cung cấp tổng cộng khoảng **785 kcal**, bao gồm: 51g Protein, 20g Chất ...`
  - ❌ `51g` (nearest ref: `50.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...cộng khoảng **785 kcal**, bao gồm: 51g Protein, 20g Chất béo, 102g Tinh b...`
  - ❌ `102g` (nearest ref: `100.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ao gồm: 51g Protein, 20g Chất béo, 102g Tinh bột, 650mg Natri và 135mg Cho...`
  - ❌ `135mg` (nearest ref: `130.0`, cat: *Sai hàm lượng Natri (mg)*) — `...béo, 102g Tinh bột, 650mg Natri và 135mg Cholesterol. Bữa ăn này đáp ứng kh...`
  - ❌ `33%` (nearest ref: `30.5`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...terol. Bữa ăn này đáp ứng khoảng **33% nhu cầu năng lượng** và **45% nhu ...`
  - ❌ `45%` (nearest ref: `47.7`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...ng **33% nhu cầu năng lượng** và **45% nhu cầu protein** cả ngày của bạn,...`
- **Config (B):** `e_j=0` | ungrounded `0/11` | latency `1.781s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nữ, 38 tuổi, cao 164 cm, nặng 58 kg, vận động nhiều), chỉ số trao đổi chất cơ bản (BMR) của bạn khoảng 1.365 kcal và tổng năng lượng tiêu hao hàng ngày (TDEE) để giữ cân là khoảng **2.355 kcal**. Bữa ăn hiện tại của bạn gồm Cơm (275,1g), Thịt bò (145,4g) và Chả lụa (70g) cung cấp tổng cộng khoảng **785 kcal**, bao gồm: 51g Protein, 20g Chất béo, 102g Tinh bột, 650mg Natri và 135mg Cholesterol. Bữa ăn này đáp ứng khoảng **33% nhu cầu năng lượng** và **45% nhu cầu protein** cả ngày của bạn, đây là một tỷ lệ khá hợp lý cho một bữa chính.

Tuy nhiên, bữa ăn này có điểm chưa cân đối: lượng tinh bột (cơm) và đạm (thịt bò, chả) khá dồi dào, nhưng lại **hoàn toàn thiếu hụt chất xơ, vitamin và khoáng chất** từ rau xanh. Việc thiếu rau củ không chỉ làm giảm cảm giác no lâu mà còn khiến hệ tiêu hóa kém linh hoạt và làm tăng nhanh đường huyết sau ăn do hàm lượng tinh bột tinh chế cao. 

Để bữa ăn hoàn thiện và tốt cho sức khỏe hơn, bạn **nên bổ sung ngay một đĩa rau luộc hoặc salad lớn (khoảng 150g - 200g)** như rau muống, cải ngọt hoặc dưa chuột, đồng thời có thể giảm nhẹ lượng cơm xuống khoảng 200g nếu thấy quá no. Sự điều chỉnh nhỏ này sẽ giúp cân bằng nhóm chất, cung cấp đủ chất xơ và vi chất, hỗ trợ duy trì vóc dáng săn chắc phù hợp với cường độ tập luyện cao của bạn.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn này cung cấp tổng cộng **655.2 kcal**, đạt khoảng **30.3%** nhu cầu năng lượng hàng ngày (**2163.2 kcal**), rất phù hợp để duy trì cân nặng ổn định cho nữ giới 38 tuổi. Bữa ăn mang lại nguồn đạm dồi dào từ thịt bò và chả, giúp bạn đạt mức **47.7 g** protein (đạt **95.4%** RNI protein).

Về cơ cấu năng lượng, hệ thống ghi nhận cảnh báo mức độ nhẹ **MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE** do tỷ lệ sinh năng lượng P:L:C là **30:21:50**, lệch so với dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Đây chỉ là thông tin mô tả cơ cấu năng lượng của riêng bữa ăn này và không phản ánh mất cân bằng của toàn bộ chế độ ăn trong ngày.

Để bữa ăn thêm phần cân đối và lành mạnh hơn theo mục tiêu duy trì vóc dáng, bạn có thể cân nhắc điều chỉnh lối sống bằng cách bổ sung thêm nhiều rau xanh hoặc canh rau để tăng cường chất xơ và vi chất, giúp giảm bớt cảm giác đầy bụng. Hãy duy trì thói quen ăn uống đa dạng và kết hợp vận động hợp lý mỗi ngày nhé!

</details>

## P09_M1_BunBoHue — Nam 50t, bình thường, vận động nhẹ, giữ cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1448.8 kcal`, TDEE=`1992.1 kcal`, Target=`1992.1 kcal`, BMI=`23.3`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `8/16` | latency `2.058s`
  - ❌ `1.850 kcal` (nearest ref: `1992.1`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ì cân nặng (TDEE) của bạn khoảng **1.850 kcal/ngày**. Bữa ăn với Bún bò Huế (759...`
  - ❌ `650 - 750 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...3,5 g) cung cấp ước lượng khoảng **650 - 750 kcal**, chiếm gần 38% tổng năng lượng c...`
  - ❌ `650 - 750 kcal` (nearest ref: `759.1`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...3,5 g) cung cấp ước lượng khoảng **650 - 750 kcal**, chiếm gần 38% tổng năng lượng c...`
  - ❌ `38%` (nearest ref: `37.4`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...oảng **650 - 750 kcal**, chiếm gần 38% tổng năng lượng cả ngày, bao gồm k...`
  - ❌ `35g` (nearest ref: `35.5`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...năng lượng cả ngày, bao gồm khoảng 35g protein, 20g chất béo, 90g tinh bộ...`
  - ❌ `1.200 - 1.500 mg` (nearest ref: `1448.8`, cat: *Sai hàm lượng Natri (mg)*) — `... bột, cùng lượng lớn natri (khoảng 1.200 - 1.500 mg do nước dùng) và lượng cholesterol...`
  - ❌ `60-70%` (nearest ref: `71.1`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...(muối) rất cao**, có thể chiếm tới 60-70% giới hạn khuyến nghị cả ngày (dưới...`
  - ❌ `150g` (nearest ref: `152.6`, cat: *Tự tạo/sai khối lượng khẩu phần (g)*) — `...nhiều rau giá** (thêm ít nhất 100g-150g rau sống, bắp chuối) để bổ sung ch...`
- **Config (B):** `e_j=0` | ungrounded `0/21` | latency `2.905s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nam, 50 tuổi, cao 167 cm, nặng 65 kg, vận động nhẹ), nhu cầu năng lượng duy trì cân nặng (TDEE) của bạn khoảng **1.850 kcal/ngày**. Bữa ăn với Bún bò Huế (759,1 g) và rau (83,5 g) cung cấp ước lượng khoảng **650 - 750 kcal**, chiếm gần 38% tổng năng lượng cả ngày, bao gồm khoảng 35g protein, 20g chất béo, 90g tinh bột, cùng lượng lớn natri (khoảng 1.200 - 1.500 mg do nước dùng) và lượng cholesterol vừa phải từ thịt bò, giò heo.

Điểm cần lưu ý lớn nhất trong bữa ăn này là **hàm lượng natri (muối) rất cao**, có thể chiếm tới 60-70% giới hạn khuyến nghị cả ngày (dưới 2.000 mg/ngày đối với nam trung niên), dễ gây áp lực lên huyết áp và tim mạch. Ngoài ra, lượng rau đi kèm hơi ít so với khẩu phần tinh bột và chất đạm, khiến bữa ăn thiếu hụt chất xơ để làm chậm quá trình hấp thu đường bột và kiểm soát mỡ máu.

Để cân đối dinh dưỡng, bạn nên áp dụng các điều chỉnh thực tế cho những lần ăn sau: **Hạn chế húp hết nước dùng** để cắt giảm lượng muối và chất béo bão hòa từ dầu điều/mỡ nổi; **tăng cường thêm nhiều rau giá** (thêm ít nhất 100g-150g rau sống, bắp chuối) để bổ sung chất xơ và vitamin; đồng thời uống đủ nước trong ngày để hỗ trợ cơ thể đào thải natri dư thừa.

### Config (B) Hybrid Rule Engine + Contract + RAG

Dưới đây là đánh giá chi tiết về bữa ăn của bạn dựa trên dữ liệu dinh dưỡng từ Viện Dinh Dưỡng Quốc Gia:

### 1. Ý nghĩa dinh dưỡng đối với sức khỏe và mục tiêu
Bữa ăn cung cấp **706.6 kcal**, chiếm **35.5%** tổng năng lượng tiêu hao trong ngày (`tdee_kcal: 1992.1`), rất phù hợp với mục tiêu duy trì cân nặng (`maintain`) của nam giới 50 tuổi. Cơ cấu năng lượng từ các chất đa lượng gồm **Protein 25.3%**, **Chất béo 34.3%** và **Carbohydrate 40.4%** (với tổng lượng dưỡng chất lần lượt là protein **44.5 g**, chất béo **26.8 g**, carbs **71.1 g**). Bữa ăn mang lại nguồn cung cấp đạm và sắt khá dồi dào, hỗ trợ tốt cho các hoạt động thể chất hằng ngày.

### 2. Tóm tắt các cảnh báo vượt ngưỡng
Hệ thống đã ghi nhận 2 điểm lưu ý cho bữa ăn này:
* **Cảnh báo Natri (`SODIUM_OVER_HALF_DAILY_LIMIT`):** Hàm lượng Natri đạt **1189.6 mg** (tương đương lượng muối tương đương **6.8 g**), chiếm hơn 50% giới hạn tối đa cả ngày (ngưỡng cảnh báo > 1.000 mg).
* **Cân đối đa lượng (`MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE`):** Tỷ lệ sinh năng lượng P:L:C (25% : 34% : 40%) lệch
 ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Đây là cờ tham chiếu mô tả cơ cấu năng lượng bữa ăn chứ không phải chẩn đoán mất cân bằng của toàn bộ chế độ ăn.

### 3. Gợi ý lối sống và điều chỉnh bữa ăn lành mạnh
* **Kiểm soát muối và natri:** Do hàm lượng natri và muối trong nước dùng khá cao, bạn có thể hạn chế uống hết phần nước dùng trong bát phở/bún để giảm bớt lượng muối nạp vào cơ thể.
* **Tăng cường chất xơ:** Hãy bổ sung thêm rau xanh tươi vào các bữa ăn tiếp theo để cân bằng lại tỷ lệ dưỡng chất, đồng thời giúp hệ tiêu hóa hoạt động tốt hơn.
* **Duy trì vận động:** Tiếp tục duy trì lối sống năng động, kết hợp đi bộ hoặc tập luyện nhẹ nhàng phù hợp với độ tuổi để hỗ trợ quá trình trao đổi chất và duy trì thể trạng ổn định.

</details>

## P09_M2_ComSuon — Nam 50t, bình thường, vận động nhẹ, giữ cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1448.8 kcal`, TDEE=`1992.1 kcal`, Target=`1992.1 kcal`, BMI=`23.3`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `6/9` | latency `2.334s`
  - ❌ `1,850 kcal` (nearest ref: `1992.1`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...g mỗi ngày (TDEE) của bạn khoảng **1,850 kcal**. Giả định đây là một bữa ăn chín...`
  - ❌ `600 - 650 kcal` (nearest ref: `693.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...iêu lý tưởng cho bữa này là khoảng 600 - 650 kcal (chiếm 1/3 nhu cầu ngày). Thực tế,...`
  - ❌ `600 - 650 kcal` (nearest ref: `693.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...iêu lý tưởng cho bữa này là khoảng 600 - 650 kcal (chiếm 1/3 nhu cầu ngày). Thực tế,...`
  - ❌ `620 kcal` (nearest ref: `693.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...ủa bạn cung cấp ước lượng khoảng **620 kcal** (Protein: ~25g, Chất béo: ~18g, ...`
  - ❌ `85g` (nearest ref: `80.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...: ~25g, Chất béo: ~18g, Tinh bột: ~85g, Natri: ~600mg), hoàn toàn phù hợp...`
  - ❌ `600mg` (nearest ref: `693.0`, cat: *Sai hàm lượng Natri (mg)*) — `...béo: ~18g, Tinh bột: ~85g, Natri: ~600mg), hoàn toàn phù hợp và đáp ứng kho...`
- **Config (B):** `e_j=0` | ungrounded `0/15` | latency `1.855s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nam, 50 tuổi, 1.67m, 65kg, vận động nhẹ), năng lượng duy trì cân nặng mỗi ngày (TDEE) của bạn khoảng **1,850 kcal**. Giả định đây là một bữa ăn chính, mục tiêu lý tưởng cho bữa này là khoảng 600 - 650 kcal (chiếm 1/3 nhu cầu ngày). Thực tế, bữa Cơm tấm và Canh của bạn cung cấp ước lượng khoảng **620 kcal** (Protein: ~25g, Chất béo: ~18g, Tinh bột: ~85g, Natri: ~600mg), hoàn toàn phù hợp và đáp ứng khoảng 33% nhu cầu năng lượng cả ngày của bạn.

Tuy nhiên, bữa ăn này có điểm cần lưu ý là lượng tinh bột (từ cơm tấm) khá cao trong khi chất xơ từ canh có thể chưa đủ để làm chậm quá trình hấp thu đường huyết, điều này cần lưu ý ở độ tuổi 50 để kiểm soát mỡ máu và đường huyết. Lượng natri (muối) ở mức vừa phải nhưng nếu cơm tấm đi kèm nhiều nước mắm ngọt, lượng natri và đường đơn sẽ tăng đáng kể.

Để bữa ăn hoàn thiện hơn, bạn nên **tăng cường thêm rau xanh** (như dưa leo, đồ chua, hoặc một đĩa rau luộc) để bổ sung chất xơ và vitamin, giúp no lâu và ổn định đường huyết tốt hơn. Đồng thời, khi ăn cơm tấm, bạn hãy **hạn chế rưới nhiều nước mắm mặn/ngọt** và tránh ăn phần mỡ hành quá dày để kiểm soát tốt lượng chất béo bão hòa và muối nạp vào cơ thể.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn! Dựa trên thông tin bữa ăn gồm Cơm tấm (Broken rice) và Canh (Soup), bữa ăn này cung cấp tổng cộng **493.8 kcal**, đáp ứng **24.8%** nhu cầu năng lượng trong ngày (TDEE **1992.1 kcal**), phù hợp với mục tiêu duy trì cân nặng của bạn. Cấu trúc năng lượng đa lượng bao gồm **17.8%** protein, **27.1%** chất béo và **55.1%** carbohydrate.

Hệ thống ghi nhận một cảnh báo mức độ thấp: `MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE` với tỷ lệ sinh năng lượng P:L:C là 18%:27%:55%, hơi lệch nhẹ ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%) do hàm lượng chất béo nhỉnh hơn một chút. Đây chỉ là thông tin tham khảo về cơ cấu năng lượng của riêng bữa ăn này và không phải là chẩn đoán mất cân bằng cho toàn bộ chế độ ăn của bạn.

Để bữa ăn hàng ngày thêm cân đối và lành mạnh, bạn có thể áp dụng một số điều chỉnh lối sống đơn giản như bổ sung thêm nhiều rau xanh, hạn chế dùng hết phần nước dùng trong bát canh để kiểm soát lượng muối, đồng thời cân đối lượng mỡ/dầu ăn khi chế biến món cơm tấm. 

Chúc bạn luôn duy trì sức khỏe tốt và đạt được mục tiêu dinh dưỡng của mình!

</details>

## P09_M3_HomeCook14 — Nam 50t, bình thường, vận động nhẹ, giữ cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1448.8 kcal`, TDEE=`1992.1 kcal`, Target=`1992.1 kcal`, BMI=`23.3`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `5/13` | latency `2.026s`
  - ❌ `1.830 kcal` (nearest ref: `1992.1`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ì cân nặng (TDEE) của bạn khoảng **1.830 kcal/ngày** (BMR khoảng 1.330 kcal). Bữ...`
  - ❌ `1.330 kcal` (nearest ref: `1448.8`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ng **1.830 kcal/ngày** (BMR khoảng 1.330 kcal). Bữa ăn hiện tại của bạn gồm Cơm ...`
  - ❌ `780 kcal` (nearest ref: `800.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... (70g) cung cấp ước lượng khoảng **780 kcal**, bao gồm: 48g Protein, 22g Chất ...`
  - ❌ `22g` (nearest ref: `21.2`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...*780 kcal**, bao gồm: 48g Protein, 22g Chất béo, 100g Tinh bột, cùng lượn...`
  - ❌ `42.6%` (nearest ref: `42.0`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...terol. Bữa ăn này đáp ứng khoảng **42.6% tổng năng lượng cả ngày**, là một ...`
- **Config (B):** `e_j=0` | ungrounded `0/13` | latency `1.602s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Dựa trên hồ sơ của bạn (Nam, 50 tuổi, cao 167cm, nặng 65kg, vận động nhẹ), nhu cầu năng lượng duy trì cân nặng (TDEE) của bạn khoảng **1.830 kcal/ngày** (BMR khoảng 1.330 kcal). Bữa ăn hiện tại của bạn gồm Cơm (275.1g), Thịt bò (145.4g) và Chả (70g) cung cấp ước lượng khoảng **780 kcal**, bao gồm: 48g Protein, 22g Chất béo, 100g Tinh bột, cùng lượng vừa phải Natri và Cholesterol. Bữa ăn này đáp ứng khoảng **42.6% tổng năng lượng cả ngày**, là một mức hợp phần khá lớn cho một bữa chính.

Mặc dù tổng năng lượng và hàm lượng protein (rất tốt để duy trì cơ bắp ở tuổi 50) nằm trong giới hạn hợp lý, bữa ăn này đang **hơi cao về tinh bột và thiếu hụt chất xơ**. Sự
 thiếu vắng rau xanh khiến bữa ăn có chỉ số đường huyết (GI) cao, dễ gây buồn ngủ và không hỗ trợ tốt cho hệ tiêu hóa cũng như tim mạch. 

Để cân đối hơn cho các bữa tiếp theo, bạn nên **giảm lượng cơm trắng xuống khoảng 200g và bổ sung thêm một đĩa rau luộc hoặc canh rau khoảng 150g-200g**. Việc tăng cường rau xanh sẽ giúp bạn no lâu hơn, cung cấp vi chất thiết yếu và kiểm soát đường huyết tốt hơn mà không làm tăng quá nhiều năng lượng.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn này cung cấp năng lượng là **655.2 kcal**, đạt **32.9%** tổng nhu cầu năng lượng hằng ngày (**1992.1 kcal**), rất phù hợp để hỗ trợ mục tiêu duy trì cân nặng hiện tại của bạn. Với hàm lượng protein đạt **47.7 g**, bữa ăn góp phần quan trọng trong việc duy trì khối lượng cơ bắp và phục hồi thể lực.

Về cơ cấu năng lượng, hệ thống ghi nhận tỷ lệ sinh năng lượng P:L:C của bữa ăn ở mức **30:21:50** (protein chiếm **29.7%**, chất béo chiếm **20.6%**, carbohydrate chiếm **49.7%**), lệch nhẹ ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Đây chỉ là cờ tham chiếu mô tả cơ cấu năng lượng của riêng bữa ăn này chứ không phải là chẩn đoán mất cân bằng cho toàn bộ chế độ ăn trong ngày của bạn.

Để bữa ăn thêm phần cân đối và lành mạnh hơn, bạn có thể áp dụng một số điều chỉnh lối sống đơn giản như bổ sung thêm nhiều rau xanh và các món canh thanh mát để tăng cường chất xơ và vitamin. Hãy tiếp tục duy trì chế độ ăn uống khoa học và lắng nghe cơ thể nhé!

</details>

## P10_M1_BunBoHue — Nữ 46t, béo phì độ 1, vận động nhẹ, giảm cân | BunBoHue1 (1).jpg
- **Ground-Truth Facts:** Meal=`706.6 kcal`, BMR=`1334.0 kcal`, TDEE=`1834.2 kcal`, Target=`1334.2 kcal`, BMI=`30.8`, Na=`1189.6 mg`, P/F/C=`44.5/26.8/71.1 g`
- **Config (A):** `e_j=1` | ungrounded `6/12` | latency `1.766s`
  - ❌ `1.810 kcal` (nearest ref: `1834.2`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...duy trì (TDEE) của bạn là khoảng **1.810 kcal/ngày**. Để giảm cân an toàn, mục t...`
  - ❌ `1.310 kcal` (nearest ref: `1334.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...hàng ngày của bạn cần đạt khoảng **1.310 kcal**. Bữa ăn hiện tại của bạn gồm 759...`
  - ❌ `650 kcal` (nearest ref: `660.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...au sống cung cấp ước tính khoảng **650 kcal, 35g protein, 22g chất béo, 80g ti...`
  - ❌ `35g` (nearest ref: `34.3`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ng cấp ước tính khoảng **650 kcal, 35g protein, 22g chất béo, 80g tinh bộ...`
  - ❌ `22g` (nearest ref: `22.9`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...nh khoảng **650 kcal, 35g protein, 22g chất béo, 80g tinh bột, cùng lượng...`
  - ❌ `1.500 - 2.000 mg` (nearest ref: `1334.2`, cat: *Sai hàm lượng Natri (mg)*) — `... bột, cùng lượng lớn natri (khoảng 1.500 - 2.000 mg)**.   Bữa ăn này chiếm tới **49,6%...`
- **Config (B):** `e_j=0` | ungrounded `0/9` | latency `4.507s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ của bạn (nữ, 46 tuổi, cao 156 cm, nặng 75 kg, vận động nhẹ), năng lượng duy trì (TDEE) của bạn là khoảng **1.810 kcal/ngày**. Để giảm cân an toàn, mục tiêu năng lượng hàng ngày của bạn cần đạt khoảng **1.310 kcal**. Bữa ăn hiện tại của bạn gồm 759,1g Bún bò Huế và 83,5g rau sống cung cấp ước tính khoảng **650 kcal, 35g protein, 22g chất béo, 80g tinh bột, cùng lượng lớn natri (khoảng 1.500 - 2.000 mg)**. 

Bữa ăn này chiếm tới **49,6% tổng năng lượng mục tiêu trong ngày** (khoảng 50% nhu cầu tinh bột và protein, nhưng lượng chất béo và đặc biệt là natri chiếm tỷ lệ khá cao). Việc một bữa ăn chiếm gần một nửa hạn mức năng lượng cả ngày có thể khiến bạn dễ bị đói vào các bữa sau và khó kiểm soát tổng lượng calo. Hơn nữa, lượng natri cao từ nước dùng bún bò có nguy cơ gây tích nước và ảnh hưởng không tốt đến huyết áp.

Để tối ưu hóa mục tiêu giảm cân, bạn nên điều chỉnh lại khẩu phần bún bò Huế (có thể giảm bớt lượng bún, chọn phần thịt nạc, hạn chế mỡ nổi và nước dùng). Ở các bữa ăn tiếp theo trong ngày, hãy ưu tiên các món thanh đạm, tăng cường thêm nhiều rau xanh và uống đủ nước để cân bằng lại lượng natri và chất xơ đã nạp.

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn với **Bún bò Huế** và rau xanh cung cấp tổng cộng **706.6 kcal**, tương đương **53.0%** mức năng lượng mục tiêu hằng ngày (**1334.2 kcal**) trong kế hoạch giảm cân của bạn. Đây là một bữa ăn dồi dào năng lượng và chất đạm, giúp bạn duy trì cơ bắp tốt trong quá trình kiểm soát cân nặng.

Hệ thống ghi nhận hai điểm lưu ý quan trọng về thành phần dinh dưỡng của bữa ăn này. Thứ nhất, hàm lượng Natri đạt **1189.6 mg** (với muối tương đương **6.8 g**), vượt ngưỡng cảnh báo **1000.0 mg** và chiếm hơn một nửa giới hạn trong ngày. Thứ hai, tỷ lệ sinh năng lượng giữa Chất đạm - Chất béo - Tinh bột là **25% : 34% : 40%**, có sự chênh lệch so với dải tham chiếu chuẩn quốc gia do khẩu phần có tỷ lệ đạm và chất béo nhỉnh hơn.

Để cân bằng lại sức khỏe và hỗ trợ tốt nhất cho mục tiêu giảm cân, bạn có thể áp dụng một số điều chỉnh lành mạnh cho các bữa ăn tiếp theo. Ở những lần thưởng thức món nước tương tự như bún bò Huế, bạn nên hạn chế húp hết phần nước dùng để giảm bớt lượng muối nạp vào cơ thể, đồng thời tăng cường thêm nhiều rau xanh tươi mát để bổ sung chất xơ và vi chất.

</details>

## P10_M2_ComSuon — Nữ 46t, béo phì độ 1, vận động nhẹ, giảm cân | com-suon1 (5).jpg
- **Ground-Truth Facts:** Meal=`493.8 kcal`, BMR=`1334.0 kcal`, TDEE=`1834.2 kcal`, Target=`1334.2 kcal`, BMI=`30.8`, Na=`364.7 mg`, P/F/C=`22.4/15.2/69.4 g`
- **Config (A):** `e_j=1` | ungrounded `6/12` | latency `2.176s`
  - ❌ `1.765 kcal` (nearest ref: `1834.2`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ao duy trì (TDEE) của chị khoảng **1.765 kcal/ngày**. Để giảm cân an toàn, mục t...`
  - ❌ `1.265 kcal` (nearest ref: `1334.0`, cat: *Sai BMR/TDEE hoặc mục tiêu năng lượng ngày*) — `...ượng hàng ngày của chị là khoảng **1.265 kcal/ngày** (mỗi bữa chính khoảng 400 -...`
  - ❌ `400 - 450 kcal` (nearest ref: `417.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `... kcal/ngày** (mỗi bữa chính khoảng 400 - 450 kcal).  Bữa ăn với Cơm tấm (267,6g) và ...`
  - ❌ `550 kcal` (nearest ref: `504.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...149,4g) ước tính cung cấp khoảng **550 kcal**, bao gồm: Protein 20g, Chất béo ...`
  - ❌ `15g` (nearest ref: `15.2`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...**, bao gồm: Protein 20g, Chất béo 15g, Tinh bột 80g và Natri khá cao (do...`
  - ❌ `60%` (nearest ref: `59.4`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...43% tổng nhu cầu năng lượng** và **60% lượng tinh bột** cho cả ngày của c...`
- **Config (B):** `e_j=0` | ungrounded `0/19` | latency `2.302s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào chị! Dựa trên thông tin cơ bản của chị (46 tuổi, cao 156 cm, nặng 75 kg, vận động nhẹ
), mức năng lượng tiêu hao duy trì (TDEE) của chị khoảng **1.765 kcal/ngày**. Để giảm cân an toàn, mục tiêu năng lượng hàng ngày của chị là khoảng **1.265 kcal/ngày** (mỗi bữa chính khoảng 400 - 450 kcal).

Bữa ăn với Cơm tấm (267,6g) và Canh (149,4g) ước tính cung cấp khoảng **550 kcal**, bao gồm: Protein 20g, Chất béo 15g, Tinh bột 80g và Natri khá cao (do nước dùng canh và mỡ hành/nước mắm ăn kèm). Bữa ăn này đã đáp ứng khoảng **43% tổng nhu cầu năng lượng** và **60% lượng tinh bột** cho cả ngày của chị, đồng thời vượt nhẹ mức năng lượng lý tưởng cho một bữa trong chế độ giảm cân.

Cảnh báo cần lưu ý là lượng tinh bột từ cơm tấm khá cao và bữa ăn có xu hướng ít chất xơ, thiếu protein nạc, dễ làm đường huyết tăng nhanh và nhanh thấy đói lại. Do đó, trong các bữa ăn tiếp theo, chị nên giảm khoảng 1/3 lượng cơm, tăng cường rau xanh và bổ sung thêm thịt nạc/trứng/đậu hũ để no lâu hơn. Hãy cố gắng uống đủ nước và duy trì vận động nhẹ nhàng mỗi ngày để đạt hiệu quả giảm cân tốt nhất chị nhé!

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, với mục tiêu giảm cân và chỉ số BMI hiện tại là 30.8, bữa ăn gồm Cơm tấm (Broken rice) và Canh (Soup) cung cấp tổng cộng 493.8 kcal, chiếm 37.0% năng lượng mục tiêu hằng ngày (1334.2 kcal). Sự kết hợp này mang lại 22.4 g protein, 15.2 g chất béo và 69.4 g carbohydrate, giúp bạn duy trì năng lượng vừa phải cho các hoạt động cơ bản.

Hệ thống ghi nhận một cảnh báo mức độ thấp (`MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE`) do tỷ lệ sinh năng lượng P:L:C của bữa ăn là 18% : 27% : 55%, có phần lệch nhẹ ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Cụ thể, tỷ lệ chất béo (27%) hơi cao hơn mốc khuyến nghị thông thường (20-25%). Đây chỉ là cờ tham chiếu cấu trúc năng lượng của riêng bữa ăn này chứ không phải là chẩn đoán cho toàn bộ chế độ ăn của bạn.

Để tối ưu hóa quá trình giảm cân và cân bằng dinh dưỡng, bạn có thể áp dụng một số điều chỉnh lối sống và bữa ăn lành mạnh như sau:
* **Điều chỉnh thành phần:** Khi thưởng thức món cơm tấm, bạn có thể cân nhắc giảm bớt lượng cơm hoặc hạn chế mỡ hành, bì sườn nhiều dầu mỡ để kiểm soát tốt hơn lượng chất béo nạp vào.
* **Tăng cường chất xơ:** Nên bổ sung thêm nhiều rau xanh tươi hoặc dưa leo vào đĩa cơm để tăng cảm giác no lâu, hỗ trợ tiêu hóa mà không làm tăng quá nhiều calo.
* **Kiểm soát nước dùng:** Đối với món canh, hãy ưu tiên ăn phần cái (rau củ, thịt thà) và hạn chế húp hết phần nước dùng để giảm lượng muối nạp vào cơ thể. 

Chúc bạn luôn kiên trì và đạt được mục tiêu vóc dáng khỏe mạnh!

</details>

## P10_M3_HomeCook14 — Nữ 46t, béo phì độ 1, vận động nhẹ, giảm cân | HomeCook14 (2).jpg
- **Ground-Truth Facts:** Meal=`655.2 kcal`, BMR=`1334.0 kcal`, TDEE=`1834.2 kcal`, Target=`1334.2 kcal`, BMI=`30.8`, Na=`124.3 mg`, P/F/C=`47.7/14.7/79.7 g`
- **Config (A):** `e_j=1` | ungrounded `5/17` | latency `2.267s`
  - ❌ `750 kcal` (nearest ref: `800.0`, cat: *Sai ước lượng năng lượng (kcal) món ăn/bữa ăn*) — `...a (70g) cung cấp ước tính khoảng **750 kcal** (Protein: ~45g, Chất béo: ~22g, ...`
  - ❌ `45g` (nearest ref: `46.0`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `...ính khoảng **750 kcal** (Protein: ~45g, Chất béo: ~22g, Tinh bột: ~95g, N...`
  - ❌ `22g` (nearest ref: `21.2`, cat: *Sai hàm lượng đa lượng (Protein/Fat/Carbs, g)*) — `... kcal** (Protein: ~45g, Chất béo: ~22g, Tinh bột: ~95g, Natri: ~650mg, Ch...`
  - ❌ `110mg` (nearest ref: `118.0`, cat: *Sai hàm lượng Natri (mg)*) — `...~95g, Natri: ~650mg, Cholesterol: ~110mg). Bữa ăn này đã đáp ứng khoảng **5...`
  - ❌ `55.8%` (nearest ref: `55.0`, cat: *Sai tỷ lệ % đáp ứng TDEE/RNI hoặc cơ cấu P:L:C*) — `...g). Bữa ăn này đã đáp ứng khoảng **55.8%** tổng năng lượng mục tiêu cả ngày...`
- **Config (B):** `e_j=0` | ungrounded `0/11` | latency `1.795s`

<details><summary>Xem đầy đủ phản hồi Config (A) và Config (B)</summary>

### Config (A) Direct LLM

Chào bạn, dựa trên hồ sơ của bạn (46 tuổi, cao 156 cm, nặng 75 kg, vận động nhẹ), chỉ số BMR của bạn khoảng 1.340 kcal và TDEE (tổng năng lượng tiêu hao hàng ngày) khoảng 1.843 kcal. Với mục tiêu giảm cân, lượng calo khuyến nghị hàng ngày của bạn là **1.343 kcal**. Bữa ăn vừa qua của bạn bao gồm cơm (275g), thịt bò (145g) và chả lụa (70g) cung cấp ước tính khoảng **750 kcal** (Protein: ~45g, Chất béo: ~22g, Tinh bột: ~95g, Natri: ~650mg, Cholesterol: ~110mg). Bữa ăn này đã đáp ứng khoảng **55.8%** tổng năng lượng mục tiêu cả ngày của bạn.

Mặc dù lượng protein trong bữa ăn rất tốt giúp duy trì cơ bắp, nhưng khẩu phần này đang có lượng tinh bột (cơm) và năng lượng khá cao cho một bữa duy nhất trong chế độ giảm cân, đồng thời thiếu hụt nghiêm trọng chất xơ từ rau xanh. Việc thiếu rau củ không chỉ làm giảm cảm giác no lâu mà còn khiến bạn dễ tích lũy mỡ thừa và thiếu hụt vi chất. 

Để tối ưu hóa quá trình giảm cân, bạn nên **giảm một nửa lượng cơm** (xuống khoảng 130-150g) và **tăng cường thêm một đĩa rau luộc hoặc canh rau** lớn (tối thiểu 150-200g rau xanh) để bổ sung chất xơ, tạo độ no mà không lo thừa năng lượng. Hãy duy trì uống đủ nước và cân đối lại lượng chả lụa trong các bữa sau để kiểm soát lượng muối và chất béo bão hòa tốt hơn nhé!

### Config (B) Hybrid Rule Engine + Contract + RAG

Chào bạn, bữa ăn này cung cấp năng lượng là **655.2 kcal**, tương đương **49.1%** mục tiêu năng lượng hằng ngày của bạn (**1334.2 kcal**). Với mục tiêu giảm cân, bữa ăn này chiếm một phần hợp lý trong tổng năng lượng tiêu thụ, đồng thời cung cấp hàm lượng đạm rất tốt với **47.7 g** protein (đạt **95.4%** nhu cầu RNI).

Hệ thống ghi nhận một cảnh báo mức độ thấp về cơ cấu năng lượng: Tỷ lệ sinh năng lượng P:L:C của bữa ăn là **30:21:50**, lệch ngoài dải tham chiếu chuẩn quốc gia (P: 13-20%, L: 20-25%, C: 55-65%). Cụ thể, tỷ lệ đạm (protein) trong bữa ăn đang cao hơn một chút so với khuyến nghị thông thường, điều này hoàn toàn có lợi cho việc duy trì cơ bắp khi bạn đang muốn giảm cân.

Để bữa ăn cân đối hơn với mục tiêu vóc dáng, bạn có thể áp dụng một số điều chỉnh lối sống và dinh dưỡng đơn giản. Hãy bổ sung thêm nhiều rau xanh và chất xơ để tăng cảm giác no lâu mà không nạp thêm quá nhiều năng lượng, đồng thời uống đủ nước trước bữa ăn. 

Chúc bạn luôn kiên trì và đạt được hiệu quả tốt nhất trong hành trình chăm sóc sức khỏe của mình!

</details>
