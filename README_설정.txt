NHL 확률판 저장소 설정 (한 번만)

1. 새 저장소를 만든다: 이름은 길고 무작위로 (예: nhl-5b4ebd981e78f88f), 공개(Public), README 추가 체크 안 함.
2. 이 폴더의 모든 파일을 올린다. 숨김 폴더 .github 도 함께 (workflows/update.yml).
3. 설정 > Pages > Build and deployment > Deploy from a branch > main / (root) > Save.
4. 설정 > Actions > General > Workflow permissions > Read and write permissions > Save.
5. 설정 > Secrets and variables > Actions > New repository secret
   이름 ODDS_API_KEY, 값은 the-odds-api.com 에서 받은 무료 키.
6. Actions 탭 > update > Run workflow 로 한 번 실행해 본다. data 폴더가 갱신되고 Pages 주소가 열리면 끝.

주소: https://아이디.github.io/저장소이름/
폰 사파리에서 열고 공유 > 홈 화면에 추가.

폴더 설명
  index.html, manifest, 아이콘    페이지
  data/                          페이지가 읽는 파일 (자동 갱신)
  scripts/run.py                 10분마다 하는 일(일정, 점수, 배당, 채점)
  scripts/predict.py             예측 자리표시 (모델 번들이 검증되면 채움)
  tests/test_run.py              모의 응답 시험 (python3 tests/test_run.py)
