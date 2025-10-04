"""
LangGraph 기반 팩트체크 자동화 에이전트
문장 분리 → Check-worthy 판단 → 웹 검색 → 최종 판단
"""

from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
import re
import os
import json
from datetime import datetime

from checkworthy_rag import CheckworthyRAG
from web_search import WebSearchCollector


# State 정의
class FactCheckState(TypedDict):
    """팩트체크 워크플로우 상태"""
    input_text: str  # 입력 텍스트
    sentences: List[str]  # 문장 리스트
    current_sentence_idx: int  # 현재 처리 중인 문장 인덱스
    results: List[dict]  # 각 문장의 분석 결과
    final_output: dict  # 최종 JSON 출력


class FactCheckAgent:
    """팩트체크 자동화 에이전트"""

    def __init__(self, gemini_api_key=None):
        # API 키 설정
        self.api_key = gemini_api_key

        print("🔧 팩트체크 에이전트 초기화 중...")

        # 모듈 초기화
        self.checkworthy_rag = CheckworthyRAG(gemini_api_key=self.api_key)
        self.web_search = WebSearchCollector(gemini_api_key=self.api_key)

        # LangGraph 워크플로우 구성
        self.workflow = self._build_workflow()

    def _build_workflow(self) -> StateGraph:
        """LangGraph 워크플로우 구축"""
        workflow = StateGraph(FactCheckState)

        # 노드 추가
        workflow.add_node("split_sentences", self.split_sentences)
        workflow.add_node("check_worthy", self.check_worthy_analysis)
        workflow.add_node("web_search", self.web_search_node)
        workflow.add_node("final_verdict", self.final_verdict_node)
        workflow.add_node("next_sentence", self.next_sentence)
        workflow.add_node("compile_results", self.compile_results)

        # 엣지 설정
        workflow.set_entry_point("split_sentences")
        workflow.add_edge("split_sentences", "check_worthy")
        workflow.add_conditional_edges(
            "check_worthy",
            self.should_search_web,
            {
                "search": "web_search",
                "skip": "next_sentence"
            }
        )
        workflow.add_edge("web_search", "final_verdict")
        workflow.add_edge("final_verdict", "next_sentence")
        workflow.add_conditional_edges(
            "next_sentence",
            self.should_continue,
            {
                "continue": "check_worthy",
                "end": "compile_results"
            }
        )
        workflow.add_edge("compile_results", END)

        return workflow.compile()

    def split_sentences(self, state: FactCheckState) -> FactCheckState:
        """1단계: 문장 분리"""
        text = state['input_text']

        # 문장 분리 (정규표현식)
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]

        state['sentences'] = sentences
        state['current_sentence_idx'] = 0
        state['results'] = []

        print(f"✂️  문장 분리: {len(sentences)}개 문장")
        return state

    def check_worthy_analysis(self, state: FactCheckState) -> FactCheckState:
        """2단계: Check-worthy 판단"""
        idx = state['current_sentence_idx']
        sentence = state['sentences'][idx]

        print(f"\n[{idx+1}/{len(state['sentences'])}] 분석: {sentence}")

        # RAG 기반 Check-worthy 판단
        analysis = self.checkworthy_rag.analyze(sentence)

        print(f"  Check-worthy: {analysis['is_checkworthy']} (점수: {analysis['final_score']:.2f})")

        # 결과 저장
        result = {
            'sentence': sentence,
            'checkworthy_analysis': analysis,
            'references': None,
            'verdict': None
        }

        if not state.get('results'):
            state['results'] = []
        state['results'].append(result)

        return state

    def should_search_web(self, state: FactCheckState) -> str:
        """Check-worthy 판단에 따라 웹 검색 수행 여부 결정"""
        current_result = state['results'][-1]
        is_checkworthy = current_result['checkworthy_analysis']['is_checkworthy']

        if is_checkworthy:
            print("  → 웹 검색 수행")
            return "search"
        else:
            print("  → 웹 검색 생략 (Not Check-worthy)")
            # 판단 유보로 설정
            current_result['verdict'] = {
                'verdict': 'Not Check-worthy',
                'confidence': 0,
                'reasoning': '팩트체크가 필요하지 않은 문장입니다.',
                'references': []
            }
            state['results'][-1] = current_result
            return "skip"

    def web_search_node(self, state: FactCheckState) -> FactCheckState:
        """3단계: 웹 검색"""
        current_result = state['results'][-1]
        sentence = current_result['sentence']

        print("  🔍 웹 검색 중...")
        references = self.web_search.search_references(sentence)
        current_result['references'] = references

        print(f"  참조 자료: {len(references)}개")

        return state

    def final_verdict_node(self, state: FactCheckState) -> FactCheckState:
        """4단계: 최종 판단"""
        current_result = state['results'][-1]
        sentence = current_result['sentence']
        references = current_result['references']

        print("  ⚖️  최종 판단 중...")
        verdict = self.web_search.analyze_verdict(sentence, references)
        current_result['verdict'] = verdict

        print(f"  결과: {verdict['verdict']} (신뢰도: {verdict['confidence']}%)")

        return state

    def should_continue(self, state: FactCheckState) -> str:
        """다음 문장 처리 여부 결정"""
        if state['current_sentence_idx'] + 1 < len(state['sentences']):
            return "continue"
        else:
            return "end"

    def next_sentence(self, state: FactCheckState) -> FactCheckState:
        """다음 문장으로 이동"""
        state['current_sentence_idx'] += 1
        return state

    def compile_results(self, state: FactCheckState) -> FactCheckState:
        """5단계: 최종 결과 JSON 생성"""
        print("\n📊 결과 정리 중...")

        final_output = {
            'input_text': state['input_text'],
            'timestamp': datetime.now().isoformat(),
            'total_sentences': len(state['sentences']),
            'checkworthy_count': sum(1 for r in state['results'] if r['checkworthy_analysis']['is_checkworthy']),
            'sentences_analysis': []
        }

        for result in state['results']:
            sentence_output = {
                'sentence': result['sentence'],
                'checkworthy': {
                    'is_checkworthy': result['checkworthy_analysis']['is_checkworthy'],
                    'final_score': result['checkworthy_analysis']['final_score'],
                    'rag_score': result['checkworthy_analysis']['rag_score'],
                    'llm_decision': result['checkworthy_analysis']['llm_decision'],
                    'reasoning': result['checkworthy_analysis']['reasoning']
                },
                'verdict': result['verdict'] if result['verdict'] else None
            }
            final_output['sentences_analysis'].append(sentence_output)

        state['final_output'] = final_output

        return state

    def run(self, input_text: str, save_path: str = None) -> dict:
        """팩트체크 실행"""
        print(f"\n{'='*80}")
        print("🚀 팩트체크 자동화 시작")
        print(f"{'='*80}\n")

        # 초기 상태
        initial_state = {
            'input_text': input_text,
            'sentences': [],
            'current_sentence_idx': 0,
            'results': [],
            'final_output': {}
        }

        # 워크플로우 실행 (recursion_limit 증가)
        final_state = self.workflow.invoke(
            initial_state,
            config={"recursion_limit": 100}
        )

        # 결과 저장
        output = final_state['final_output']

        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(output, f, ensure_ascii=False, indent=2)
            print(f"\n✅ 결과 저장: {save_path}")

        print(f"\n{'='*80}")
        print("🎉 팩트체크 완료")
        print(f"{'='*80}\n")

        return output
