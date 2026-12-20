## 개요 (KOR)
본 릴리즈는 **보건의료 빅데이터 개방포털 업무안내·FAQ 기반 한국어 Q&A 응용 모델(LoRA 어댑터)** 배포용 번들입니다. 
일괄 다운로드(번들): https://github.com/DonghanYu/OpnAI/releases/tag/5.1
⚠️ **베이스 모델 가중치는 포함하지 않습니다.** (사용자 환경에서 별도 준비 필요)

## 포함 파일 (KOR)
저장소에는 코드와 정책 문서만 있고, 어댑터 가중치는 릴리스 번들(zip)에 들어 있습니다.

| 위치 | 파일 | 설명 |
| --- | --- | --- |
| 저장소 | `training_v1.5.py` | LoRA 학습 스크립트 |
| 저장소 | `solar_web_faq70.py` | Flask 기반 상담 웹 서비스 |
| 저장소 | `LICENSE`, `USAGE_POLICY.md`, `NOTICE.md` | 라이선스·이용 정책 |
| 저장소 | `example.png`, `example2.png` | 웹 화면 예시 |
| 릴리스 번들 | `outputs/hira_lora_20251217_001/final_model/` | `adapter_model.bin`, `adapter_config.json`, 토크나이저 파일, `README.md` |

## 사용 방법 (KOR)
1) 릴리스 자산(zip)을 내려받아 압축을 풉니다.
2) 베이스 모델(SOLAR-10.7B-Instruct-v1.0, 미포함)을 `./model/SOLAR-10.7B-Instruct-v1.0`에 둡니다.
3) 필요한 패키지를 설치합니다: `torch`, `transformers`, `peft`, `flask` (GPU 환경 권장)
4) 웹 서비스를 실행합니다.

```bash
python solar_web_faq70.py --port 8888 \
  --base_model ./model/SOLAR-10.7B-Instruct-v1.0 \
  --lora_model ./outputs/hira_lora_20251217_001/final_model
```

5) 브라우저에서 `http://127.0.0.1:8888/opnAI`를 엽니다. 프록시 경유 환경(`/proxy/<포트>/opnAI`)에서도 같은 화면이 동작합니다.

학습을 다시 하려면 `python training_v1.5.py --help`로 인자를 확인하세요. 기본 경로(`--base_dir`, `--dataset_path`)는 학습 서버 기준이므로 환경에 맞게 지정해야 합니다.

## 라이선스 (KOR)
- 저작권: 건강보험심사평가원(HIRA)
- 라이선스: CC BY-NC 4.0
- **상업적 이용 금지 / Commercial license is not provided.**
- 상세: `LICENSE`, `USAGE_POLICY.md`, `NOTICE.md`

---

## Overview (ENG)
This release provides a **Korean Q&A application model (LoRA adapter)** bundle.  
⚠️ **Base model weights are NOT included** and must be obtained separately by the user.

## How to use (ENG)
- Download and unzip the release bundle, place the base model at `./model/SOLAR-10.7B-Instruct-v1.0`, install `torch`, `transformers`, `peft`, `flask`.
- Run `python solar_web_faq70.py --port 8888` and open `http://127.0.0.1:8888/opnAI`.
- Adapter path: `./outputs/hira_lora_20251217_001/final_model`

## License (ENG)
- Copyright: HIRA
- License: CC BY-NC 4.0
- **Commercial use is prohibited / No commercial license is provided.**
