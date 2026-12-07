# SENTINEL — Version 1.0

**Multi-Camera Security Intelligence Prototype — Real CITIC video tests + local RTSP camera bridge**

> تنبيه مهم: ده **Prototype** للاختبار والتحضير لتركيب الكاميرات، مش منتج أمني معتمد أو نظام دخول مبني على هوية الشخص. كل Global ID تقدير بصري غير مؤكد. ممنوع استخدامه وحده لاتخاذ قرار بمنع الدخول أو معاقبة حد.

## 1. إيه اللي بقى موجود في V1؟

- نفس فيديوهات CITIC الأصلية الثلاثة موجودة داخل المشروع: `HallWide`, `PF`, `PC`. مش محتاج تعيد رفعهم.
- Streamlit: عرض الفيديوهات، detections وByteTrack، نتائج Cross-Camera، Timeline وتقارير.
- **إصلاحات V1:** رفض التداخل الزمني غير المبرر، إصلاح قرار المرشحين المتشابهين، منع ربط Track بأكثر من Successor أو Predecessor، تقسيم Local ID لما الشخص يختفي مدة طويلة، ومونتاج يحترم Camera Time Offsets (ويعرض المدة الزمنية المشتركة فقط).
- **Room/Door Topology:** ملف JSON لتعريف الغرف، مكان كل كاميرا، وأزمنة الانتقالات المسموح بها. *لا يوجد تخمين لخريطة مبنى CITIC*.
- **Review-only Security Alerts:** احتمال انتقال لغرفة حساسة، مع كاميرتي المصدر والهدف، وقت الحدث، ودرجة التشابه heuristic. التنبيهات لا تدّعي التحقق من الهوية أو التصريح الأمني.
- **Possible Next Camera:** الكاميرات التالية المحتملة حسب خريطة الانتقالات؛ ليست تنبؤًا دقيقًا أو Alarm لغياب الشخص.
- **Live Bridge:** سكريبت `live_bridge.py` بيقبل IP-camera URLs من Environment Variables، وإعادة محاولة اتصال بعد الانقطاع، ويشغّل Tracker مستقل لكل كاميرا، ويحفظ Monitoring Status وEvents SQLite محليًا.
- **Retention helper:** أداة `cleanup_runs.py` بنمط dry-run افتراضيًا.

## 2. تشغيل المشروع الحالي على Windows 11

1. فك ضغط الـZIP في فولدر عادي، وافتح الفولدر الناتج `SENTINEL_VERSION_1` (مثلاً `D:\SENTINEL_VERSION_1`) (يفضل مسار قصير بالإنجليزي).
2. ثبّت **Python 3.11 x64** مع Python Launcher. تأكد أن عندك اتصال إنترنت عند أول تشغيل لتنزيل الحزم وأوزان YOLO / ResNet إذا لزم.
3. افتح **`START_WINDOWS.bat`**. هيجهّز `.venv` ويشغل Streamlit.
4. افتح العنوان اللي يظهر، عادة `http://localhost:8501`.
5. من **Run AI** اختر 3 الكاميرات، وابدأ HSV baseline لو عايز تشغيل أسرع. اختَر ResNet18 لو المكتبات والوزن متاحين؛ ده **مش Person Re-ID متخصص**. لو عندك ONNX Person Re-ID متوافق تقدر تحدد مساره.
6. شوف **Cross-Camera Journeys** و **Events & Review**، ثم **Reports & Evaluation**.

**مهم:** لا ننسب لنفسنا دقة Re-ID حقيقية قبل اختبار على GT مناسب. CITIC GT المرفق فيه World Coordinates، مش Boxes/IDs لكل كاميرا لتقييم الهوية آليًا.

## 3. إزاي أجهز كاميرات حقيقية بعد كده؟

الملفات الجاهزة:
- `configs/site_example.json` : رسم غرف افتراضي ***كمثال للهيكل فقط***؛ غيره لغرفك وأبوابك الفعلية وزمن الانتقال بعد قياسه.
- `configs/live_cameras.example.json`: كاميرات باسم `CAM_01`,`CAM_02`,`CAM_03` مع أسماء Environment Variables بدل كتابة كلمات السر في ملفات المشروع.
- `live_bridge.py`: القارئ والمعالج التجريبي للـRTSP (يعمل خارج Streamlit).
- `START_LIVE_WINDOWS.bat`: مشغّل مساعد بعد إعداد البيئة والمتغيرات.

### توصيل RTSP (PowerShell)

خلّي كل كاميرا متاحة على شبكة محلية مصرح بها، وخد رابط RTSP الصحيح من إعدادات الشركة المصنعة/الـNVR. **الأرقام التالية مجرد أمثلة** وليست روابط حقيقية:

```powershell
cd D:\SENTINEL_VERSION_1
.\.venv\Scripts\Activate.ps1
$env:SENTINEL_CAM_01_URL = 'rtsp://USER:PASSWORD@192.168.1.10:554/stream1'
$env:SENTINEL_CAM_02_URL = 'rtsp://USER:PASSWORD@192.168.1.11:554/stream1'
$env:SENTINEL_CAM_03_URL = 'rtsp://USER:PASSWORD@192.168.1.12:554/stream1'
python live_bridge.py --config configs/live_cameras.example.json
```

لو PowerShell رفض `Activate.ps1` بسبب سياسة الـExecutionPolicy، استخدم مباشرة `.\.venv\Scripts\python.exe live_bridge.py --config configs/live_cameras.example.json` من غير Activate.

الـBridge هيكتب:
- `live_output/bridge_status.json`: حالة كاميرات + عدد Frames + نتائج ربط مؤقتة واقتراحات الكاميرا التالية.
- `live_output/events.sqlite3`: سجل تنبيهات انتقال غرف للمراجعة.
- `live_output/previews/*.jpg` **فقط** لما تفعّل `"save_previews": true` في config. لا تفعلها إلا في بيئة مرخصة ومع سياسة حفظ ومحو معتمدة.

شغل Streamlit في نافذة تانية، وادخل تبويب **Live Camera Bridge**، واضغط **Refresh local bridge status**. لوقف الجسر استخدم `Ctrl+C`.

### تجربة بسيطة من غير كاميرات

ممكن تغير ملف Config جديد لتشغيل `live_bridge.py` على ملفات MP4 موجودة عندك، بدل `env_var` حط `"path": "D:/Videos/camera1.mp4"` لكل كاميرا (لا تغيّر اسم الكاميرا إلا لما تعكسه في ملف site JSON). ده بيختبر Transport وليس دقة Re-ID. الفيديوهات المحلية بتتقرأ بأقصى سرعة ممكنة بدل توقيت Real-Time، لذلك أزمنة الانتقال عبر الكاميرات **للتجربة فقط** وليست قياسًا ميدانيًا.

## 4. إعداد الغرف والبوابات — الجزء الجديد

كل غرفة فيها `restricted: true/false`. كل كاميرا لها `room`. لكل اتجاه انتقال حقيقي حط Rule بالشكل:

```json
{"from":"CAM_01","to":"CAM_02","min_seconds":1,"max_seconds":20,"overlapping_views":false}
```

لو الأوض **منفصلة**، خليك `overlapping_views:false`. لو مجال رؤية الكاميرتين فيه منطقة مشتركة متحقَّق منها، ممكن true بعد اختبار ميداني. وجود Rule لا يعني أن الشخص له صلاحية دخول؛ ده محتاج Access Control مستقل.

**لتحليل تسجيلات جديدة:** انسخ `site_example.json` لملف جديد وغيّر أسماء الكاميرات بالضبط حسب ملفات التسجيل، ثم داخل Streamlit حط مسار JSON في `Site topology JSON` بعد التأكد من صحته. ما تستخدمش مثال `CAM_01` على فيديوهات CITIC لأن خريطته افتراضية ومش متطابقة.

## 5. نموذج Re-ID، التدريب، والمخاطر

- Default: HSV histogram (سريع، ضعيف لو ملابس متشابهة).
- ImageNet ResNet18: Visual embedding أقوى أحيانًا، لكنه مش مدرّب خصيصًا لإعادة تعريف الأشخاص.
- ONNX Person Re-ID: تقدر تزوده بنفسك، بشرط التأكد من Input Normalization والتصاريح والحقوق. **مفيش Weights متخصصة مرفقة**.
- الـGlobal IDs في Offline Analysis للـRun فقط. في Live Bridge هي Provisional **ويمكن تتغير عبر التحديثات / Reconnect**. مستحيل نعتبرها هوية مؤسسية ثابتة بدون اختبار إضافي.
- تشغيل عدة كاميرات مع YOLO مستقل لكل كاميرا ممكن يستهلك VRAM كبيرة. اختبر الـFPS والـLatency على جهازك الفعلي.
- مرجع الوقت لازم يتزامن بين الكاميرات (NTP)، والـLive Bridge يستخدم توقيت استقبال الـFrame؛ ضبط Clock Drift الحقيقي يحتاج تكامل متقدم.
- الـSecurity Alerts هنا **review-only**؛ لا توجد Password/User Authentication أو Remote HTTPS API أو RBAC أو SIEM، ولا تشفير للداتا المخزنة. لا تعرّض البرنامج للإنترنت أو شبكة غير موثوقة.

## 6. الأمان والخصوصية والإتاحة

- ثبّت الكاميرات في منطقة مُصرَّح بها مع إشعارات واضحة للأشخاص وفق القوانين والسياسات المحلية. قلل مدة الاحتفاظ بالفيديوهات، وخزنها على جهاز محمي.
- ما تبعتش صور الأشخاص أو روابط RTSP الحقيقية في GitHub أو لأي طرف غير مخول. ملفات `live_output` و`runs` ضمن `.gitignore`.
- حذف التقارير القديمة مع مراجعة قبل التنفيذ:

```powershell
python cleanup_runs.py --older-than-days 30
python cleanup_runs.py --older-than-days 30 --execute
```

- لو هتدمجه مع System Production، هتحتاج قبلها اختبارات كاميرات حقيقية، Authentication وRBAC وAudit Log، إدارة أعطال، retention، Policies، مراقبة صحة الـGPU، وحماية Network.

## 7. اختبارات V1

من فولدر المشروع:

```powershell
python -m pip install -r requirements-test.txt
python -m pytest -q
python validate_setup.py
```

تم اختبار Core + topology + mocked local live transport، وعمل Real CITIC MP4 smoke test بمشغّل تجريبي محلي. لا تدّعي التقارير أن ده تشغيل YOLO حقيقي أو تقييم IDF1. تفاصيل أكثر في `VALIDATION_V1.md`.

## 8. حقوق الاستخدام

فيديوهات CITIC تحت **CC BY-NC-SA 4.0**: للاستخدام غير التجاري مع الالتزام بالنَّسب والتراخيص. Ultralytics لها **AGPL-3.0 أو Enterprise** حسب حالة استخدامك. راجع الحقوق قبل أي نسخة تجارية.
