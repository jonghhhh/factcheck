"""
팩트체크 자동화 시스템 메인 실행 스크립트
"""

from factcheck_agent import FactCheckAgent
from dotenv import load_dotenv
import os
import json


def main():
    # 환경 변수 로드 (../.env)
    env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
    load_dotenv(env_path)

    # GEMINI_API_KEY 가져오기
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        print("❌ 오류: GEMINI_API_KEY를 찾을 수 없습니다.")
        print(f"   .env 파일 경로: {env_path}")
        return

    # 에이전트 초기화
    agent = FactCheckAgent(gemini_api_key=gemini_api_key)

    # 테스트 텍스트
    test_text = """
▷ 편상욱/사회자: 이준석 후보 답변해 주시죠.

▶ 이준석/개혁신당: 저성장은 모두에게 고통입니다. 그런데 이재명 후보는 호텔 예약을 취소해도 돈만 돌면 경제가 살아난다며 돈 풀기식 괴짜 경제학을 말씀하셨습니다. 그러나 경제 성장은 그런 식으로 이루어지지 않습니다. 성장의 본질은 생산성의 향상입니다. 수요를 억지로 부풀려서는 산업이 경쟁력을 가질 수 없습니다. 우리는 수출로 먹고사는 나라입니다. 국제 과학기술 패권 경쟁에서 살아남아야 경쟁력 있는 상품을 만들 수 있습니다. 사람의 역량을 키워야 AI와 로봇에 대체되지 않고 일자리도 지킬 수 있습니다. 민생도 외면하지 않겠습니다. 지금처럼 고물가, 저수요 상황에서 무작정 돈을 풀면 자영업자는 재료비와 임대료 부담만 늘 것입니다. 빚으로 쌓은 성장은 모래 위의 사상누각입니다. 우리는 IMF를 통해 그 뼈 아픈 교훈을 이미 겪었습니다. 저는 지역의 경제 현실에 맞게 최저임금을 자율 조정할 수 있도록 제도를 만들겠습니다. 자영업자의 숨통부터 틔우겠습니다. 저 이준석, 포퓰리즘이 아닌 실력으로 돈 풀기가 아닌 교육과 생산성으로 대한민국을 다시 성장시키겠습니다. 40년 만에 내란을 가까스로 극복한 우리 대한민국이 이번에는 30년 만에 또다시 IMF와 같은 환란을 맞이할 수는 없습니다.

    """.strip()

    # 팩트체크 실행
    result = agent.run(
        input_text=test_text,
        save_path='factcheck_result.json'
    )

    # 결과 요약 출력
    print("\n" + "="*80)
    print("📋 결과 요약")
    print("="*80)
    print(f"총 문장: {result['total_sentences']}개")
    print(f"Check-worthy: {result['checkworthy_count']}개\n")

    for i, analysis in enumerate(result['sentences_analysis'], 1):
        print(f"[{i}] {analysis['sentence']}")
        print(f"    Check-worthy: {analysis['checkworthy']['is_checkworthy']}")
        if analysis['verdict']:
            print(f"    판단: {analysis['verdict']['verdict']} (신뢰도: {analysis['verdict']['confidence']}%)")
        print()

    print("\n✅ 완료! factcheck_result.json 파일을 확인하세요.\n")


if __name__ == "__main__":
    main()
