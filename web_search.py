"""
웹 검색 및 참조문 수집 모듈
DuckDuckGo를 사용한 팩트체크 참조 자료 수집
"""

from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import re


class WebSearchCollector:
    """웹 검색 기반 참조문 수집"""

    def __init__(self, gemini_api_key=None):
        # DuckDuckGo 검색 설정
        self.search_wrapper = DuckDuckGoSearchAPIWrapper(max_results=10)
        self.search_tool = DuckDuckGoSearchResults(api_wrapper=self.search_wrapper)

        # LLM for summarization
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=gemini_api_key,
            temperature=0
        )

    def search_references(self, sentence: str) -> list:
        """문장에 대한 참조 자료 검색"""
        # 1차 검색: 전체 문장으로 팩트체크
        query = f"{sentence} 팩트체크"
        results = self._perform_search(query)

        # 검색 결과가 없으면 문장 요약 후 재검색
        if not results or len(results) < 3:
            short_query = self._summarize_sentence(sentence)
            query = f"{short_query} 팩트체크"
            results = self._perform_search(query)

        return results

    def _perform_search(self, query: str) -> list:
        """실제 검색 수행"""
        try:
            search_results = self.search_tool.invoke(query)
            # 결과 파싱
            results = []
            if isinstance(search_results, str):
                # 결과를 파싱하여 구조화
                entries = search_results.split('\n\n')
                for entry in entries:
                    if entry.strip():
                        results.append({
                            'content': entry.strip(),
                            'query': query
                        })
            return results[:10]
        except Exception as e:
            print(f"검색 오류: {e}")
            return []

    def _summarize_sentence(self, sentence: str) -> str:
        """문장을 7개 단어 이하로 요약"""
        prompt = f"""다음 문장의 핵심 키워드만 7개 단어 이하로 추출하세요.

문장: {sentence}

핵심 키워드만 간단히 작성하세요 (예: "대통령 지지율 57% 상승"):"""

        response = self.llm.invoke(prompt)
        summary = response.content.strip()

        # 길이 제한
        words = summary.split()
        if len(words) > 7:
            summary = ' '.join(words[:7])

        return summary

    def analyze_verdict(self, sentence: str, references: list) -> dict:
        """참조 자료를 바탕으로 최종 판단"""
        if not references:
            return {
                'verdict': '판단 유보',
                'confidence': 0,
                'reasoning': '참조 자료가 충분하지 않습니다.',
                'references': []
            }

        # 참조 자료 텍스트 결합
        ref_text = "\n\n".join([f"[참조 {i+1}]\n{ref['content']}" for i, ref in enumerate(references[:10])])

        prompt = f"""다음 주장에 대해 참조 자료를 바탕으로 팩트체크 판단을 내리세요.

<주장>
{sentence}
</주장>

<참조 자료>
{ref_text}
</참조 자료>

<판단 기준>
- 사실: 충분한 긍정 근거만 존재 (부정 근거 없음)
- 대체로 사실: 긍정 근거가 우세하나 일부 부정 근거 존재
- 사실 반 거짓 반: 긍정·부정 근거가 혼재 (절반씩)
- 대체로 거짓: 부정 근거가 우세하나 일부 긍정 근거 존재
- 거짓: 논리적 근거 전혀 없음
- 판단 유보: 자료 부족·판정 불가
</판단 기준>

다음 형식으로만 답변하세요:
판단: [사실/대체로 사실/사실 반 거짓 반/대체로 거짓/거짓/판단 유보]
신뢰도: [0-100]
근거: [2-3문장으로 판단 이유 설명]"""

        response = self.llm.invoke(prompt)
        result = self._parse_verdict(response.content)
        result['references'] = references[:10]

        return result

    def _parse_verdict(self, response: str) -> dict:
        """판단 결과 파싱"""
        result = {
            'verdict': '판단 유보',
            'confidence': 0,
            'reasoning': ''
        }

        for line in response.split('\n'):
            if '판단:' in line:
                verdict_text = line.split('판단:')[1].strip()
                for v in ['사실', '대체로 사실', '사실 반 거짓 반', '대체로 거짓', '거짓', '판단 유보']:
                    if v in verdict_text:
                        result['verdict'] = v
                        break
            elif '신뢰도:' in line:
                nums = re.findall(r'\d+', line)
                result['confidence'] = int(nums[0]) if nums else 0
            elif '근거:' in line:
                result['reasoning'] = line.split('근거:')[1].strip()

        return result
