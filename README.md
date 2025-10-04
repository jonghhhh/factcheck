# 🔍 팩트체크 자동화 시스템

LangGraph 에이전트 기반 AI 자동 팩트체크 시스템

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green.svg)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.6-orange.svg)](https://langchain-ai.github.io/langgraph/)

## 📌 주요 기능

- ✅ **AI 기반 Check-worthy 판단**: RAG + LLM 하이브리드 방식
- 🔍 **자동 웹 검색**: DuckDuckGo를 통한 참조 자료 수집
- 🤖 **6단계 팩트체크**: 사실부터 거짓까지 정밀 판단
- 💾 **ChromaDB 벡터 저장소**: 23,533개 ClaimBuster 데이터셋 활용
- 🌐 **다국어 지원**: BAAI/bge-m3 임베딩 모델 (100개 언어)

## 🏗️ 시스템 구조

```
factcheck/
├── checkworthy_rag.py      # RAG 기반 Check-worthy 판단
├── web_search.py            # DuckDuckGo 웹 검색
├── factcheck_agent.py       # LangGraph 워크플로우
├── main.py                  # 메인 실행 스크립트
├── requirements.txt         # 의존성 패키지
├── PROCESS_EXPLANATION.md   # 상세 프로세스 설명
└── chroma_db/              # ChromaDB 벡터 저장소 (자동 생성)
```

## 🚀 워크플로우

### 상세 단계

1. **문장 분리**: 입력 텍스트를 문장 단위로 분리
2. **Check-worthy 판단**:
   - RAG: ChromaDB에서 유사 문장 10개 검색
   - LLM: Gemini 2.5 Flash가 맥락 분석
   - 가중평균: `RAG 40% + LLM 60%`
3. **웹 검색**: Check-worthy 문장만 DuckDuckGo 검색
4. **최종 판단**: 참조문 기반 6단계 판단
   - 사실 / 대체로 사실 / 사실 반 거짓 반 / 대체로 거짓 / 거짓 / 판단 유보
5. **JSON 저장**: 모든 분석 결과를 구조화

## 📦 설치

### 1. 저장소 클론

```bash
git clone https://github.com/jonghhhh/factcheck.git
cd factcheck
```

### 2. 가상환경 생성 (권장)

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### 3. 패키지 설치

```bash
pip install -r requirements.txt
```

## ⚙️ 환경 설정

`.env` 파일 생성 (프로젝트 상위 디렉토리 또는 현재 디렉토리):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

> 💡 Gemini API 키는 [Google AI Studio](https://aistudio.google.com/app/apikey)에서 무료로 발급받을 수 있습니다.

## 🎯 사용법

### 기본 실행

```bash
python main.py
```

### 결과 확인

결과는 `factcheck_result.json`에 저장됩니다:

```json
{
  "input_text": "원본 텍스트",
  "total_sentences": 4,
  "checkworthy_count": 2,
  "sentences_analysis": [
    {
      "sentence": "분석된 문장",
      "checkworthy": {
        "is_checkworthy": true,
        "final_score": 0.68,
        "rag_score": 0.45,
        "llm_decision": "Check-worthy",
        "reasoning": "판단 근거"
      },
      "verdict": {
        "verdict": "사실",
        "confidence": 95,
        "reasoning": "판단 이유",
        "references": [...]
      }
    }
  ]
}
```

## 📊 데이터셋

- **ClaimBuster**: 23,533개 영어 팩트체크 데이터
- **임베딩**: BAAI/bge-m3 (다국어 지원)
- **저장소**: ChromaDB (최초 실행 시 자동 생성)

## 🛠️ 기술 스택

| 카테고리 | 기술 |
|---------|------|
| **LLM** | Google Gemini 2.5 Flash |
| **프레임워크** | LangChain, LangGraph |
| **벡터 DB** | ChromaDB |
| **임베딩** | BAAI/bge-m3 (SentenceTransformers) |
| **웹 검색** | DuckDuckGo Search API |
| **데이터** | HuggingFace Datasets |

## 📖 상세 문서

- [PROCESS_EXPLANATION.md](PROCESS_EXPLANATION.md): 전체 프로세스 상세 설명
  - RAG 점수 계산 방법
  - LLM 판단 프롬프트
  - 신뢰도 계산 로직
  - 코드 단위 분석

## 🐛 알려진 이슈

1. **웹 검색 파싱**: DuckDuckGo 결과가 하나의 문자열로 병합되는 문제
2. **RAG 점수 낮음**: ClaimBuster가 영어 데이터셋이라 한국어 문장과 유사도가 낮음

## 🔮 향후 계획

- [ ] 한국어 팩트체크 데이터셋 추가
- [ ] 웹 검색 파싱 로직 개선
- [ ] Streamlit 웹 인터페이스 추가
- [ ] 다중 LLM 지원 (Claude, GPT-4 등)

## 📄 라이선스

MIT License

## 👤 Author

[@jonghhhh](https://github.com/jonghhhh)

---

⭐ 이 프로젝트가 도움이 되셨다면 Star를 눌러주세요!
