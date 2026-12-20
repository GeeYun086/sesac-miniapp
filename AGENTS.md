# 미니 앱

## 실행
- 앱 실행: uv run streamlit run app.py
- 패키지는 uv add 로 더한다. pip 은 쓰지 않는다

## 규칙
- 작업 전에 requirements.md 를 먼저 읽는다
- 앱과 자동 평가의 Solar 답변은 app.py의 structured_reply에서 ChatUpstage를 쓰고, 임베딩은 rag.py에서 UpstageEmbeddings를 쓴다
- 답, 화면 글, commit 메시지는 한국어로 쓴다

## 하지 말 것
- .env 를 열거나 고치지 않는다
- API 키, 실명, 연락처를 코드, README, 화면 글, 답에 적지 않는다
- .github 폴더는 고치지 않는다
- 묻지 않고 파일을 지우지 않는다
- app.py 의 "바꿀 자리" 주석은 지우지 않는다

## README 자동 기록
- 파일을 바꾸는 요청을 받을 때마다 README.md 맨 아래 "프롬프트와 수정 이력" 표에 한 줄을 더한다
- 한 줄에는 날짜, 받은 요청(길면 핵심만 요약), 바꾼 파일, 바꾼 내용을 적는다
- 앞에 적힌 줄은 고치지 않는다
- 파일을 바꾸지 않은 질문은 적지 않는다
- 키, 실명, 연락처는 적지 않는다
