"""
RAG 기반 Check-worthy 판단 모듈
다국어 임베딩을 사용하여 ClaimBuster 데이터셋 검색 및 LLM 판단
ChromaDB를 사용한 영구 벡터 저장
"""

from datasets import load_dataset
import pandas as pd
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbeddings(Embeddings):
    """SentenceTransformer를 LangChain Embeddings로 래핑"""

    def __init__(self, model_name='BAAI/bge-m3'):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


class CheckworthyRAG:
    """다국어 RAG 기반 Check-worthy 판단 (ChromaDB 사용)"""

    def __init__(self, embedding_model='BAAI/bge-m3', gemini_api_key=None, persist_directory='./chroma_db'):
        print("  임베딩 모델 로딩 중...")
        self.embeddings = SentenceTransformerEmbeddings(embedding_model)

        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=gemini_api_key,
            temperature=0
        )

        self.persist_directory = persist_directory
        self.vectorstore = self._load_or_create_vectorstore()

    def _load_or_create_vectorstore(self):
        """ChromaDB 로드 또는 생성"""
        if os.path.exists(self.persist_directory) and os.listdir(self.persist_directory):
            print("  기존 ChromaDB 로드 중...")
            vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name="claimbuster"
            )
            print(f"  ChromaDB 로드 완료 ({vectorstore._collection.count()}개 문서)")
            return vectorstore
        else:
            print("  ChromaDB 생성 중...")
            return self._create_vectorstore()

    def _create_vectorstore(self):
        """ClaimBuster 데이터셋으로 ChromaDB 생성"""
        print("  ClaimBuster 데이터셋 로딩 중...")
        dataset = load_dataset("Nithiwat/claimbuster", split="train")
        df = pd.DataFrame(dataset)

        texts = df['text'].tolist()
        metadatas = [
            {
                'label': int(row['checkworthiness']),
                'label_text': 'Check-worthy' if row['checkworthiness'] == 1 else 'Not Check-worthy'
            }
            for _, row in df.iterrows()
        ]

        print(f"  데이터셋: {len(texts)}개 로드 완료")
        print("  임베딩 생성 및 ChromaDB 저장 중... (5-10분 소요)")

        vectorstore = Chroma.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas,
            persist_directory=self.persist_directory,
            collection_name="claimbuster"
        )

        print("  ChromaDB 생성 완료!")
        return vectorstore

    def retrieve_similar_examples(self, query_text, top_k=10):
        """ChromaDB에서 유사 예제 검색"""
        results = self.vectorstore.similarity_search_with_score(query_text, k=top_k)

        examples = []
        for doc, score in results:
            examples.append({
                'text': doc.page_content,
                'label': doc.metadata.get('label_text', 'Unknown'),
                'similarity': float(1 - score)  # ChromaDB는 distance를 반환하므로 유사도로 변환
            })
        return examples

    def analyze(self, sentence: str) -> dict:
        """문장 분석 및 Check-worthy 판단"""
        # RAG 검색
        similar_examples = self.retrieve_similar_examples(sentence, top_k=10)

        # RAG 기반 점수 계산
        rag_score = sum(
            ex['similarity'] if ex['label'] == 'Check-worthy' else 0
            for ex in similar_examples
        ) / len(similar_examples)

        # LLM 판단
        examples_text = "\n".join([
            f"- [{ex['label']}] \"{ex['text']}\" (유사도: {ex['similarity']:.3f})"
            for ex in similar_examples[:5]
        ])

        prompt = f"""다음 문장이 팩트체크가 필요한지 판단하세요.

<판단 기준>
Check-worthy (팩트체크 필요):
- 검증 가능한 사실 주장 (구체적 숫자, 통계, 백분율)
- 중요한 정책/사건 진술
- 논란의 여지가 있는 주장 (인과관계, 비교, 영향 예측)
- 출처가 명시된 주장

Not Check-worthy:
- 의견, 감정, 가치 판단
- 일상적/일반적 사실
- 검증 불가능한 추상적 개념
</판단 기준>

<유사 예제>
{examples_text}
</유사 예제>

<분석할 문장>
"{sentence}"
</분석할 문장>

다음 형식으로만 답변하세요:
판단: [Check-worthy 또는 Not Check-worthy]
신뢰도: [0-100]
이유: [간단한 설명]"""

        response = self.llm.invoke(prompt)
        llm_result = self._parse_response(response.content)

        # 종합 판단
        final_score = (rag_score * 0.4 + (llm_result.get('confidence', 50) / 100) * 0.6)
        is_checkworthy = llm_result.get('decision') == 'Check-worthy' and final_score > 0.5

        return {
            'sentence': sentence,
            'is_checkworthy': is_checkworthy,
            'rag_score': rag_score,
            'llm_decision': llm_result.get('decision'),
            'llm_confidence': llm_result.get('confidence'),
            'final_score': final_score,
            'reasoning': llm_result.get('reasoning'),
            'similar_examples': similar_examples[:3]
        }

    def _parse_response(self, response: str) -> dict:
        """LLM 응답 파싱"""
        result = {'decision': None, 'confidence': 50, 'reasoning': ''}

        for line in response.split('\n'):
            if '판단:' in line:
                result['decision'] = 'Check-worthy' if 'Check-worthy' in line and 'Not' not in line.split('판단:')[1] else 'Not Check-worthy'
            elif '신뢰도:' in line:
                import re
                nums = re.findall(r'\d+', line)
                result['confidence'] = int(nums[0]) if nums else 50
            elif '이유:' in line:
                result['reasoning'] = line.split('이유:')[1].strip()

        return result
