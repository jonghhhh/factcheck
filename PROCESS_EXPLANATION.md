# 팩트체크 시스템 상세 설명

## 📌 예시 문장 분석

```
"그런데 이재명 후보는 호텔 예약을 취소해도 돈만 돌면 경제가 살아난다며 돈 풀기식 괴짜 경제학을 말씀하셨습니다."
```

---

## 1️⃣ Check-worthy 판단 (RAG + LLM)

### 1-1. RAG 검색 (상위 10개 유사 문장 검색)

**코드 위치**: `checkworthy_rag.py` 89-100줄

```python
def retrieve_similar_examples(self, query_text, top_k=10):
    results = self.vectorstore.similarity_search_with_score(query_text, k=top_k)

    examples = []
    for doc, score in results:
        examples.append({
            'text': doc.page_content,
            'label': doc.metadata.get('label_text', 'Unknown'),
            'similarity': float(1 - score)  # distance → similarity 변환
        })
    return examples
```

#### 🔍 동작 과정:

1. **입력 문장 임베딩**
   - 문장을 BAAI/bge-m3 모델로 벡터화 (768차원)
   - 예: "이재명 후보는..." → [0.12, -0.34, 0.56, ...]

2. **ChromaDB에서 유사도 검색**
   - ChromaDB에 저장된 23,533개 ClaimBuster 문장과 비교
   - 코사인 유사도 계산 (거리가 아닌 각도 기반)
   - 상위 10개 추출

3. **거리 → 유사도 변환**
   - ChromaDB는 **distance**(거리)를 반환: 0에 가까울수록 유사
   - `similarity = 1 - distance`로 변환: 1에 가까울수록 유사
   - 예: distance=0.2 → similarity=0.8

#### 📊 검색 결과 예시 (상위 10개):

```
1. [Check-worthy] "The president claimed unemployment is at 3.5%" (유사도: 0.45)
2. [Not Check-worthy] "I think the policy is good" (유사도: 0.38)
3. [Check-worthy] "GDP growth reached 4% this year" (유사도: 0.35)
4. [Check-worthy] "The bill will create 2 million jobs" (유사도: 0.32)
5. [Not Check-worthy] "We need to work together" (유사도: 0.30)
6. [Check-worthy] "Inflation rose to 5.4%" (유사도: 0.28)
7. [Not Check-worthy] "The meeting was held yesterday" (유사도: 0.25)
8. [Check-worthy] "Government spending increased by $500B" (유사도: 0.22)
9. [Not Check-worthy] "The economy is important" (유사도: 0.20)
10. [Check-worthy] "The senator said taxes will be cut" (유사도: 0.18)
```

---

### 1-2. RAG 점수 계산

**코드 위치**: `checkworthy_rag.py` 107-111줄

```python
rag_score = sum(
    ex['similarity'] if ex['label'] == 'Check-worthy' else 0
    for ex in similar_examples
) / len(similar_examples)
```

#### 🧮 계산 과정:

**규칙**: Check-worthy 문장의 유사도만 합산하고 평균 계산

```
Check-worthy 유사도 합계:
= 0.45 + 0 + 0.35 + 0.32 + 0 + 0.28 + 0 + 0.22 + 0 + 0.18
= 1.80

RAG 점수 = 1.80 / 10 = 0.18
```

**실제 결과**: `"rag_score": 0.02388477325439453`

→ 매우 낮은 점수: ClaimBuster 데이터셋(영어)과 한국어 문장이 의미적으로 많이 다름

---

### 1-3. LLM 판단

**코드 위치**: `checkworthy_rag.py` 114-148줄

#### 📝 LLM에게 보내는 프롬프트:

```
다음 문장이 팩트체크가 필요한지 판단하세요.

<판단 기준>
Check-worthy (팩트체크 필요):
- 검증 가능한 사실 주장 (구체적 숫자, 통계, 백분율)
- 중요한 정책/사건 진술
- 논란의 여지가 있는 주장
- 출처가 명시된 주장

<유사 예제> (상위 5개만 전달)
- [Check-worthy] "The president claimed unemployment is at 3.5%" (유사도: 0.450)
- [Not Check-worthy] "I think the policy is good" (유사도: 0.380)
- [Check-worthy] "GDP growth reached 4% this year" (유사도: 0.350)
- [Check-worthy] "The bill will create 2 million jobs" (유사도: 0.320)
- [Not Check-worthy] "We need to work together" (유사도: 0.300)

<분석할 문장>
"그런데 이재명 후보는 호텔 예약을 취소해도 돈만 돌면 경제가 살아난다며
돈 풀기식 괴짜 경제학을 말씀하셨습니다."

다음 형식으로만 답변하세요:
판단: [Check-worthy 또는 Not Check-worthy]
신뢰도: [0-100]
이유: [간단한 설명]
```

#### 🤖 LLM 응답 (Gemini 2.5 Flash):

```
판단: Check-worthy
신뢰도: 95
이유: 특정 정치인의 발언을 인용하며 경제 정책 및 그 효과에 대한 주장을 담고 있습니다.
이는 중요한 정책 진술이자 논란의 여지가 있는 경제적 인과관계 주장으로,
발언의 사실 여부와 내용의 타당성 모두 팩트체크가 필요합니다.
```

#### 📊 파싱 결과 (코드 165-177줄):

```python
llm_result = {
    'decision': 'Check-worthy',
    'confidence': 95,
    'reasoning': '특정 정치인의 발언을 인용하며...'
}
```

---

### 1-4. 최종 점수 계산

**코드 위치**: `checkworthy_rag.py` 150-152줄

```python
final_score = (rag_score * 0.4 + (llm_result.get('confidence', 50) / 100) * 0.6)
is_checkworthy = llm_result.get('decision') == 'Check-worthy' and final_score > 0.5
```

#### 🧮 가중 평균 계산:

```
final_score = (RAG 점수 × 0.4) + (LLM 신뢰도/100 × 0.6)
            = (0.0239 × 0.4) + (95/100 × 0.6)
            = 0.00956 + 0.57
            = 0.5796 (약 0.58)
```

**가중치 설명**:
- RAG 40%: 과거 데이터 패턴 기반
- LLM 60%: 맥락적 이해 능력 우선

**최종 판단**:
- `llm_decision == 'Check-worthy'` ✅
- `final_score (0.58) > 0.5` ✅
- → **is_checkworthy = True**

#### 📤 Check-worthy 단계 최종 출력:

```json
{
  "is_checkworthy": true,
  "final_score": 0.5795539093017578,
  "rag_score": 0.02388477325439453,
  "llm_decision": "Check-worthy",
  "llm_confidence": 95,
  "reasoning": "특정 정치인의 발언을 인용하며 경제 정책 및 그 효과에 대한 주장..."
}
```

---

## 2️⃣ 웹 검색 (DuckDuckGo)

**코드 위치**: `web_search.py` 28-60줄

### 2-1. 검색 쿼리 생성

```python
query = f"{sentence} 팩트체크"
# → "이재명 후보는 호텔 예약을 취소해도 돈만 돌면 경제가 살아난다며
#     돈 풀기식 괴짜 경제학을 말씀하셨습니다. 팩트체크"
```

### 2-2. DuckDuckGo 검색

```python
search_results = self.search_tool.invoke(query)
```

DuckDuckGo API는 **텍스트 문자열**을 반환:

```
snippet: May 19, 2025 · 이준석 후보는 토론에서 "이재명 후보는 호텔 예약을 취소해도...
title: 이준석 돈 풀기식 괴짜 경제학 … 이재명 호텔경제론 비판
link: https://www.hankyung.com/article/2025051805361

snippet: May 19, 2025 · 이준석 후보는 토론에서 "이재명 후보는 호텔 예약을...
title: 이준석 "돈 풀기식 괴짜 경제학"… 이재명 '호텔경제론' 비판
link: https://news.nate.com/view/20250519n00345

snippet: May 18, 2025 · 이 후보는 18일 서울 마포구 상암 SBS 스튜디오에서...
title: '괴짜경제학' '허황됐다'… 이재명 맹공격한 이준석
link: https://www.kmib.co.kr/article/view.asp?arcid=0028122656

...
```

### 2-3. 결과 파싱 (코드 48-57줄)

```python
entries = search_results.split('\n\n')  # 빈 줄로 구분
for entry in entries:
    if entry.strip():
        results.append({
            'content': entry.strip(),
            'query': query
        })
return results[:10]  # 상위 10개만
```

### ❓ 왜 "참조 자료: 1개"로 나오나?

**문제**: DuckDuckGo가 반환한 모든 snippet들이 **하나의 긴 문자열**로 병합됨

**원인**: `split('\n\n')`으로 파싱하지만, 실제로는 모든 내용이 붙어있음

**실제 저장된 내용** (하나의 딕셔너리):
```python
{
    'content': 'snippet: ... title: ... link: ... snippet: ... title: ... link: ...',
    'query': '이재명 후보, 돈 풀기, 경제, 괴짜 경제학 팩트체크'
}
```

→ **파싱 버그로 인해 10개 검색 결과가 1개 거대 문자열로 처리됨**

---

## 3️⃣ 최종 판단 (Verdict)

**코드 위치**: `web_search.py` 80-121줄

### 3-1. 참조 자료 텍스트 결합

```python
ref_text = "\n\n".join([
    f"[참조 {i+1}]\n{ref['content']}"
    for i, ref in enumerate(references[:10])
])
```

실제로는 1개 항목이므로:
```
[참조 1]
snippet: May 19, 2025 · 이준석 후보는 토론에서 "이재명 후보는 호텔 예약을 취소해도
돈만 돌면 (경제가) 살아난다며 돈 풀기식 괴짜 경제학을 말했다"며 "돈이 사라지지 않고
한계소비성향이 1로 계속해서 돌면 무한동력이 아니냐"고 꼬집었다.
이재명 …, title: 이준석 돈 풀기식 괴짜 경제학 … 이재명 호텔경제론 비판 | 한국 경제,
link: https://www.hankyung.com/article/2025051805361,
snippet: May 19, 2025 · 이준석 후보는 토론에서 "이재명 후보는 호텔 예약을 취소해도
돈만 돌면 (경제가) 살아난다며 돈 풀기식 괴짜 경제학을 말했다"며...
```

### 3-2. LLM 판단 프롬프트

```
다음 주장에 대해 참조 자료를 바탕으로 팩트체크 판단을 내리세요.

<주장>
그런데 이재명 후보는 호텔 예약을 취소해도 돈만 돌면 경제가 살아난다며
돈 풀기식 괴짜 경제학을 말씀하셨습니다.
</주장>

<참조 자료>
[참조 1]
snippet: May 19, 2025 · 이준석 후보는 토론에서 "이재명 후보는 호텔 예약을 취소해도
돈만 돌면 (경제가) 살아난다며 돈 풀기식 괴짜 경제학을 말했다"며...
(여러 검색 결과 포함)
</참조 자료>

<판단 기준>
- 사실: 충분한 긍정 근거만 존재 (부정 근거 없음)
- 대체로 사실: 긍정 근거가 우세하나 일부 부정 근거 존재
- 사실 반 거짓 반: 긍정·부정 근거가 혼재
- 대체로 거짓: 부정 근거가 우세하나 일부 긍정 근거 존재
- 거짓: 논리적 근거 전혀 없음
- 판단 유보: 자료 부족·판정 불가
</판단 기준>

다음 형식으로만 답변하세요:
판단: [사실/대체로 사실/사실 반 거짓 반/대체로 거짓/거짓/판단 유보]
신뢰도: [0-100]
근거: [2-3문장으로 판단 이유 설명]
```

### 3-3. LLM 응답

```
판단: 대체로 거짓
신뢰도: 90
근거: 참조 자료들은 이준석 후보가 이재명 후보의 경제학을 비판하며
"이재명 후보는 호텔 예약을 취소해도 돈만 돌면 (경제가) 살아난다며
돈 풀기식 괴짜 경제학을 말했다"고 언급했음을 보여줍니다.
즉, '돈 풀기식 괴짜 경제학'은 이준석 후보가 이재명 후보의 경제론을
비판하며 사용한 표현이지, 이재명 후보 본인이 자신의 경제학을
그렇게 지칭한 것이 아닙니다.
```

### 3-4. 신뢰도 계산

**신뢰도는 LLM이 직접 판단**합니다 (코드에서 계산하지 않음):

- LLM이 참조 자료의 **명확성**, **일관성**, **출처 수**를 종합 평가
- 0-100 사이 점수로 자체 판단
- 이 경우 90%: 여러 뉴스가 일관되게 "이준석이 비판했다"고 보도

**파싱 코드** (web_search.py 138-140줄):
```python
elif '신뢰도:' in line:
    nums = re.findall(r'\d+', line)
    result['confidence'] = int(nums[0]) if nums else 0
```

---

## 📊 최종 JSON 출력

```json
{
  "sentence": "그런데 이재명 후보는 호텔 예약을 취소해도 돈만 돌면 경제가 살아난다며 돈 풀기식 괴짜 경제학을 말씀하셨습니다.",
  "checkworthy": {
    "is_checkworthy": true,
    "final_score": 0.5795539093017578,
    "rag_score": 0.02388477325439453,
    "llm_decision": "Check-worthy",
    "llm_confidence": 95,
    "reasoning": "특정 정치인의 발언을 인용하며 경제 정책 및 그 효과에 대한 주장을 담고 있습니다..."
  },
  "verdict": {
    "verdict": "대체로 거짓",
    "confidence": 90,
    "reasoning": "참조 자료들은 이준석 후보가 이재명 후보의 경제학을 비판하며...",
    "references": [...]
  }
}
```

---

## 🐛 발견된 문제점

### 1. 웹 검색 파싱 버그
- **문제**: DuckDuckGo 결과가 하나의 문자열로 병합됨
- **영향**: "참조 자료: 1개"로 표시 (실제로는 10개 검색)
- **해결 방법**: `web_search.py` 파싱 로직 수정 필요

### 2. RAG 점수 낮음
- **원인**: ClaimBuster는 영어 데이터셋, 입력은 한국어
- **영향**: `rag_score = 0.024` (매우 낮음)
- **해결 방법**: 한국어 팩트체크 데이터셋 추가 필요

---

## 💡 요약

| 단계 | 입력 | 처리 | 출력 | 비고 |
|------|------|------|------|------|
| **RAG 검색** | 문장 | 임베딩 → 유사도 계산 | 상위 10개 예제 | 유사도 0.18~0.45 |
| **RAG 점수** | 10개 예제 | Check-worthy 유사도 평균 | 0.024 | 영어 데이터셋으로 낮음 |
| **LLM 판단** | 문장 + 상위 5개 | Gemini 2.5 Flash | Check-worthy (95%) | 맥락 이해 능력 |
| **최종 점수** | RAG + LLM | 가중평균 (40% + 60%) | 0.58 | 0.5 초과로 Check-worthy |
| **웹 검색** | 문장 | DuckDuckGo 검색 | 10개 결과 (1개로 파싱) | 파싱 버그 |
| **판단** | 참조문 | Gemini 분석 | 대체로 거짓 (90%) | LLM이 신뢰도 직접 판단 |
