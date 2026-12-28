from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import Request, urlopen
import cv2
import numpy as np
from flask import Flask, Response, request, jsonify, send_from_directory
from infer_468 import VSLPredictor as VSLWordPredictor

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(ROOT / 'VSL_Drive_review/static'))
app.config.update(MAX_CONTENT_LENGTH=128*1024*1024, MAX_FORM_PARTS=300)
predictor_word = None
predictor_sentence = None

@app.get('/')
def home():
    return app.send_static_file('index.html')

@app.get('/version')
def version():
    return jsonify(model='468', dip=True)

@app.get('/models/hand_landmarker.task')
def hand_landmarker_model():
    model_path = ROOT / 'models' / 'hand_landmarker.task'
    if not model_path.is_file():
        return jsonify(error='Chưa có models/hand_landmarker.task. Hãy chạy CHAY_468.bat để tải model MediaPipe.'), 404
    return send_from_directory(str(model_path.parent), model_path.name, conditional=True)

def bounded_frame(image):
    h,w = image.shape[:2]
    if max(h,w)>800:
        scale=800/max(h,w)
        image=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    return image

@app.get('/tts')
def tts():
    text = (request.args.get('q') or '').strip()
    if not text:
        return jsonify(error='Thiếu nội dung đọc.'), 400
    url = f'https://translate.google.com/translate_tts?ie=UTF-8&q={quote(text)}&tl=vi&client=tw-ob'
    req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urlopen(req, timeout=10) as resp:
        audio = resp.read()
    return Response(audio, mimetype='audio/mpeg')


@app.post('/predict')
def predict():
    global predictor_sentence
    if request.headers.get('X-VSL') != 'local':
        return jsonify(error='Yêu cầu không hợp lệ.'),403
    frames=[]
    try:
        if 'video' in request.files:
            with TemporaryDirectory() as temp:
                path=Path(temp)/'clip.mp4'
                request.files['video'].save(path)
                cap=cv2.VideoCapture(str(path))
                try:
                    while True:
                        ok,image=cap.read()
                        if not ok: break
                        if len(frames)>=360: raise ValueError('Chọn clip tối đa 360 khung hình.')
                        frames.append(bounded_frame(image))
                finally:
                    cap.release()
        else:
            count=int(request.form['total'])
            if not 1<=count<=240: raise ValueError('Số khung hình ngoài giới hạn.')
            for i in range(count):
                frame=cv2.imdecode(np.frombuffer(request.files[str(i)].read(),np.uint8),cv2.IMREAD_COLOR)
                if frame is None: raise ValueError('Không đọc được khung hình.')
                frames.append(bounded_frame(frame))
        mode = request.form.get('mode', 'word')
        if mode == 'word':
            active_predictor = predictor_word
        elif mode == 'sentence':
            if predictor_sentence is None:
                try:
                    from infer_ctc import VSLCTCPredictor
                    predictor_sentence = VSLCTCPredictor()
                except (ImportError, OSError, RuntimeError, ValueError, KeyError):
                    app.logger.exception("Could not initialize sentence recognition")
                    return jsonify(error='Chưa nạp được mô hình câu thử nghiệm. Bạn vẫn có thể dùng chế độ một ký hiệu.'), 503
            active_predictor = predictor_sentence
        else:
            return jsonify(error='Chế độ nhận diện không hợp lệ.'), 400
        return jsonify(model='468', mode=mode, **active_predictor.predict_clip(frames))
    except (ValueError,KeyError,cv2.error) as exc:
        return jsonify(error=str(exc)),400

if __name__=='__main__':
    predictor_word = VSLWordPredictor(mode='luon_hien')
    app.run(host='127.0.0.1',port=8765,threaded=False)
