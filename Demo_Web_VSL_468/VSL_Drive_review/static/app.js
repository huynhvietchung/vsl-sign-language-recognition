"use strict";
const $ = id => document.getElementById(id);
const paths = {
 hand:"M7 13V4a1.5 1.5 0 0 1 3 0v6V2.8a1.5 1.5 0 0 1 3 0V10 4a1.5 1.5 0 0 1 3 0v7-4a1.5 1.5 0 0 1 3 0v8a7 7 0 0 1-13 4L2 13q-1-3 2-2l3 3",
 help:"M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9a3 3 0 1 1 4 3q-1 .5-1 2M12 17h.01",
 gear:"M9 3l1-2h4l1 3 3 1 2-.4 2 4-2 2v3l2 2-2 4-3-.4-2 1-1 3h-4l-1-3-3-1-2 .4-2-4 2-2v-3l-2-2 2-4 3 .4zM16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
 camera:"M4 5h10q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2M16 10l6-4v12l-6-4",
 upload:"M12 16V2m-6 6 6-6 6 6M3 14v5q0 2 2 2h14q2 0 2-2v-5",
 expand:"M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
 wave:"M2 10v4m4-8v12m4-16v20m4-17v14m4-12v10m4-7v4",
 sound:"M2 9h4l6-5v16l-6-5H2zM16 8q4 4 0 8M19 4q7 8 0 16",
 copy:"M9 9h12v13H9zM5 16H3V2h12v3",
 trash:"M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
 play:"M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M10 8l6 4-6 4z",
 record:"M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0",
 stop:"M5 5h14v14H5z", off:"M2 2l20 20M7 5h9v5l6-4v12l-4-3M2 6v13h14"
};
function icon(k){return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[k]+'"/></svg>'}
document.querySelectorAll('[data-i]').forEach(e=>e.outerHTML=icon(e.dataset.i));
const v=$('view'),go=$('go'),other=$('other'),badge=$('badge'),file=$('file'),camDevice=$('camDevice'),duration=$('duration');
let videoFile,upload=false,stream,url,recording=false,busy=false,frames=[],brightCount=0,timer,version=0,controller,items=[],answer='',currentHistoryItem=null,retryAvailable=false;
let handLandmarker=null,handLandmarkerPromise=null,trackerEnabled=false,trackerFrame=0,lastLandmarkAt=0;
const say=t=>$('message').textContent=t;
function setRecognitionStatus(text,type='idle'){$('recognitionStatus').textContent=text;$('recognitionStatus').className='recognition-status '+type}
function state(){
 const ready=upload?!!url:!!stream;
 $('cam').setAttribute('aria-pressed',!upload);$('upload').setAttribute('aria-pressed',upload);
 $('placeholder').hidden=ready;$('placeholder').querySelector('b').textContent=upload?'Chọn video từ máy':'Camera đang tắt';
 $('placeholder').querySelector('span').textContent=upload?'Mỗi video chứa một ký hiệu':'Đặt mặt, vai và hai tay trong khung hình';
 $('frameGuide').hidden=!ready||upload;$('trackingBadge').hidden=!ready||upload;
 v.style.transform=!upload&&$('mirror').checked?'scaleX(-1)':'';$('landmarks').style.transform=!upload&&$('mirror').checked?'scaleX(-1)':'';
 v.controls=upload&&ready&&!busy;$('expand').hidden=!ready||upload;
 badge.className=recording?'rec':ready?'on':'';
 badge.textContent=busy?'Đang xử lý…':recording?'Đang ghi':upload?'Video':ready?'Camera đang bật':'Camera đang tắt';
 go.disabled=busy;go.className=recording?'stop':'';
 go.innerHTML=busy?'Đang xử lý…':recording?icon('stop')+'Dừng và nhận diện':upload?icon('upload')+(ready?'Nhận diện':'Chọn video'):ready?icon('record')+'Bắt đầu ký':icon('camera')+'Bật camera';
 other.hidden=!ready&&!busy;other.innerHTML=recording||busy?'Hủy':upload?'Đổi video':icon('off')+'Tắt camera';
 $('recMode').disabled=busy||recording;
 duration.disabled=upload||busy||recording;
 $('retry').hidden=!retryAvailable||busy||recording;
}
function stopHandTracking(){trackerEnabled=false;if(trackerFrame)cancelAnimationFrame(trackerFrame);trackerFrame=0;clearLandmarks();$('trackingBadge').hidden=true}
function clearLandmarks(){const c=$('landmarks'),cx=c.getContext('2d');cx.clearRect(0,0,c.width,c.height)}
function reset(){
 version++;controller?.abort();clearInterval(timer);frames=[];busy=recording=false;retryAvailable=false;currentHistoryItem=null;stopHandTracking();
 stream?.getTracks().forEach(t=>t.stop());stream=null;v.srcObject=null;
 v.removeAttribute('src');v.load();if(url)URL.revokeObjectURL(url);url=null;videoFile=null;
 window.speechSynthesis?.cancel();say('');state();setRecognitionStatus('Chưa có lượt nhận diện','idle');
}
$('cam').onclick=()=>{if(upload){upload=false;reset()}};
$('upload').onclick=()=>{if(!upload){upload=true;reset()}file.click()};
$('mirror').onchange=state;$('help').onclick=()=>$('guide').showModal();$('settings').onclick=()=>$('prefs').showModal();
camDevice.onchange=()=>{if(!upload&&!recording&&!busy)openCam()};
$('reopenCamera').onclick=()=>{if(!upload&&!busy)openCam()};
$('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('stage').requestFullscreen();
window.addEventListener('pagehide',reset);
file.onchange=()=>{const f=file.files[0];if(!f)return;reset();file.value='';videoFile=f;url=URL.createObjectURL(f);v.src=url;state();setRecognitionStatus('Video đã sẵn sàng · bấm Nhận diện','idle')};
v.onerror=()=>{if(url){reset();say('Trình duyệt không đọc được tệp này. Hãy thử MP4 hoặc WebM.')}};
const probe=document.createElement('canvas'),pctx=probe.getContext('2d',{willReadFrequently:true});probe.width=32;probe.height=24;
function frameBrightness(){if(!v.videoWidth||!v.videoHeight)return 0;pctx.drawImage(v,0,0,32,24);const d=pctx.getImageData(0,0,32,24).data;let s=0;for(let i=0;i<d.length;i+=4)s+=d[i]+d[i+1]+d[i+2];return s/(d.length*.75)}
async function listCams(){if(!navigator.mediaDevices?.enumerateDevices)return;const devs=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput'),cur=camDevice.value;camDevice.replaceChildren();const def=document.createElement('option');def.value='';def.textContent='Mặc định';camDevice.append(def);devs.forEach((d,i)=>{const o=document.createElement('option');o.value=d.deviceId;o.textContent=d.label||('Camera '+(i+1));camDevice.append(o)});if([...camDevice.options].some(o=>o.value===cur))camDevice.value=cur}
async function openCam(){
 const id=++version;busy=true;state();say('Hãy cho phép trình duyệt sử dụng camera.');setRecognitionStatus('Đang mở camera…','idle');
 stopHandTracking();stream?.getTracks().forEach(t=>t.stop());stream=null;
 try{
  const vc={width:{ideal:640},height:{ideal:480}};if(camDevice.value)vc.deviceId={exact:camDevice.value};
  if(!navigator.mediaDevices?.getUserMedia)throw new Error('Camera cần localhost hoặc HTTPS.');
  let s;
  try{s=await navigator.mediaDevices.getUserMedia({video:vc,audio:false})}
  catch(error){
   if(id!==version)return;
   if(!vc.deviceId||!['NotFoundError','OverconstrainedError','NotReadableError'].includes(error.name))throw error;
   camDevice.value='';
   delete vc.deviceId;
   s=await navigator.mediaDevices.getUserMedia({video:vc,audio:false});
  }
  if(id!==version){s.getTracks().forEach(t=>t.stop());return}
  stream=s;v.srcObject=s;s.getVideoTracks()[0].onended=()=>{if(stream===s){reset();say('Camera đã ngắt kết nối.')}};
  await v.play();await listCams().catch(()=>{});const activeId=s.getVideoTracks()[0].getSettings?.().deviceId;if(activeId&&[...camDevice.options].some(o=>o.value===activeId))camDevice.value=activeId;
  if(id===version){say('Giữ vai và hai tay trong khung hình. Mỗi lượt tối đa '+duration.value+' giây.');setRecognitionStatus('Camera sẵn sàng · đang bật khung xương tay','idle');startHandTracking();setTimeout(()=>{if(id===version&&stream===s&&!recording&&frameBrightness()<5)say('Khung hình camera đang đen. Mở Cài đặt (⚙) để đổi camera hoặc kiểm tra nắp che.')},500)}
 }catch(e){if(id===version){reset();say('Không mở được camera. '+(e.name==='NotAllowedError'?'Hãy cấp quyền Camera cho trang trong trình duyệt và Windows.':e.name==='NotReadableError'?'Hãy tắt camera ở tab khác hoặc kiểm tra OBS.':e.message)+'');setRecognitionStatus('Không mở được camera','error')}}
 finally{if(id===version){busy=false;state()}}
}

// MediaPipe chạy trực tiếp trong trình duyệt để vẽ landmark tay, không gửi ảnh ra ngoài máy.
async function loadHandLandmarker(){
 if(handLandmarker)return handLandmarker;
 if(!handLandmarkerPromise)handLandmarkerPromise=(async()=>{
  const {FilesetResolver,HandLandmarker}=await import('/static/mediapipe/vision_bundle.js');
  const vision=await FilesetResolver.forVisionTasks('/static/mediapipe/wasm');
  const options={baseOptions:{modelAssetPath:'/models/hand_landmarker.task',delegate:'GPU'},runningMode:'VIDEO',numHands:2};
  try{return await HandLandmarker.createFromOptions(vision,options)}catch(gpuError){options.baseOptions.delegate='CPU';return await HandLandmarker.createFromOptions(vision,options)}
 })();
 try{handLandmarker=await handLandmarkerPromise;return handLandmarker}catch(error){handLandmarkerPromise=null;throw error}
}
function startHandTracking(){
 if(!stream||upload)return;trackerEnabled=true;$('trackingBadge').textContent='Đang nạp MediaPipe…';
 loadHandLandmarker().then(()=>{if(!trackerEnabled||!stream)return;$('trackingBadge').textContent='Đưa tay vào khung hình';trackerFrame=requestAnimationFrame(trackHands)}).catch(error=>{if(!trackerEnabled)return;$('trackingBadge').textContent='Khung xương lỗi';const detail=String(error?.message||error).replace(/\s+/g,' ').slice(0,200);say('MediaPipe chưa nạp: '+detail);setRecognitionStatus('Khung xương chưa tải được · '+detail,'error')});
}
const HAND_LINKS=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
function drawHandLandmarks(result){
 const c=$('landmarks'),box=$('stage').getBoundingClientRect(),dpr=window.devicePixelRatio||1,w=Math.max(1,Math.round(box.width*dpr)),h=Math.max(1,Math.round(box.height*dpr));
 if(c.width!==w||c.height!==h){c.width=w;c.height=h}const cx=c.getContext('2d');cx.setTransform(dpr,0,0,dpr,0,0);cx.clearRect(0,0,box.width,box.height);
 const hands=result?.landmarks||[];if(!v.videoWidth||!v.videoHeight)return hands.length;
 const scale=Math.min(box.width/v.videoWidth,box.height/v.videoHeight),drawW=v.videoWidth*scale,drawH=v.videoHeight*scale,offX=(box.width-drawW)/2,offY=(box.height-drawH)/2;
 hands.forEach((points,handIndex)=>{
  const xy=points.map(p=>[offX+p.x*drawW,offY+p.y*drawH]);
  cx.lineWidth=Math.max(2,box.width/360);cx.strokeStyle=handIndex?'#68e1ff':'#6df0ac';cx.shadowColor=cx.strokeStyle;cx.shadowBlur=8;cx.beginPath();
  HAND_LINKS.forEach(([a,b])=>{cx.moveTo(xy[a][0],xy[a][1]);cx.lineTo(xy[b][0],xy[b][1])});cx.stroke();cx.shadowBlur=0;
  xy.forEach((p,i)=>{cx.beginPath();cx.arc(p[0],p[1],i%4===0?4:2.6,0,Math.PI*2);cx.fillStyle=i%4===0?'#fff':'#0c2839';cx.fill();cx.strokeStyle=handIndex?'#30c3e8':'#21c986';cx.lineWidth=1.6;cx.stroke()});
 });
 return hands.length;
}
function trackHands(now){
 if(!trackerEnabled||!stream)return;
 if(!busy&&v.readyState>=2&&now-lastLandmarkAt>85){lastLandmarkAt=now;try{const result=handLandmarker.detectForVideo(v,now),count=drawHandLandmarks(result);$('trackingBadge').textContent=count?`MediaPipe · ${count} ${count===1?'tay':'tay'}`:'Đưa tay vào khung hình'}catch{$('trackingBadge').textContent='Đang chờ camera…'}}
 trackerFrame=requestAnimationFrame(trackHands);
}
const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');
function snap(){if(canvas.width!==v.videoWidth||canvas.height!==v.videoHeight){canvas.width=v.videoWidth;canvas.height=v.videoHeight}ctx.drawImage(v,0,0);if(frameBrightness()>=5)brightCount++;return new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.95))}
let recordingStarted=0;
let wordDuration='1.2',sentenceDuration='8';
$('recMode').onchange=()=>{
 const sentence=$('recMode').value==='sentence';
 if(sentence)wordDuration=duration.value;else sentenceDuration=duration.value;
 duration.options[0].disabled=sentence;
 duration.options[1].disabled=sentence;
 duration.value=sentence?sentenceDuration:wordDuration;
};
function start(){
 frames=[];brightCount=0;currentHistoryItem=null;retryAvailable=false;recording=true;state();setAnswer('');setRecognitionStatus('Đang ghi · giữ trọn ký hiệu trong khung','active');say('Đang ghi. Bạn có thể dừng sớm hoặc chờ hết thời lượng đã chọn.');
 const startTime=recordingStarted=performance.now(),limit=Number(duration.value)||8;
 timer=setInterval(()=>{const t=(performance.now()-startTime)/1000;badge.textContent=`Đang ghi · ${t.toFixed(1)} / ${limit} s`;frames.push(snap());if(t>=limit)processClip()},limit===1.2?40:limit===2.5?75:100);
}
async function clipData(){const data=new FormData();const modeEl=document.getElementById('recMode');data.append('mode',modeEl?modeEl.value:'word');if(upload){v.pause();if(!videoFile||videoFile.size>99000000)throw Error('Chọn video nhỏ hơn 99 MB.');data.append('video',videoFile)}else{const captured=frames,n=captured.length;data.append('total',String(n));for(let i=0;i<n;i++){const image=await captured[i];if(!image)throw Error('Thiếu ảnh camera. Hãy ghi lại.');data.append(String(i),image,'frame.jpg')}}return data}
async function processClip(){
 clearInterval(timer);recording=false;busy=true;retryAvailable=false;state();setAnswer('');currentHistoryItem=null;setRecognitionStatus('Đang trích xuất đặc trưng và nhận diện…','active');say('Đang phân tích chuyển động…');
 if(!upload){clearLandmarks();$('trackingBadge').textContent='Đã ghi xong'}
 const processingStarted=performance.now();
 const id=++version;controller=new AbortController();
 try{
  if(!upload&&frames.length<8)throw Error('Lượt ghi quá ngắn. Hãy ghi lại một ký hiệu trọn vẹn.');
  if(!upload&&brightCount<4)throw Error('Khung hình camera đang đen. Hãy đổi camera hoặc kiểm tra nắp che.');
  const data=await clipData();if(id!==version)return;
  const r=await fetch('/predict',{method:'POST',body:data,headers:{'X-VSL':'local'},signal:controller.signal});
  if(!r.headers.get('content-type')?.includes('json'))throw Error('Không thể phân tích video. Thử ghi lại.');
  const result=await r.json();if(id!==version)return;if(!r.ok)throw Error(result.error);if(result.model!=='468')throw Error('Hãy khởi động lại máy chủ VSL 468.');showPredictions(result);
  if(!upload){
   const end=performance.now(),seconds=ms=>(ms/1000).toFixed(1).replace('.',',');
   say('Ghi '+seconds(processingStarted-recordingStarted)+' s · xử lý '+seconds(end-processingStarted)+' s · tổng '+seconds(end-recordingStarted)+' s');
  }
 }catch(e){if(id===version){const message=e instanceof TypeError?'Không kết nối được dịch vụ nhận diện trên máy.':e.message;say(message);setRecognitionStatus(message,'error')}}
 finally{if(id===version){frames=[];busy=false;retryAvailable=true;state()}}
}
go.onclick=()=>{if(busy)return;if(upload)return url?processClip():file.click();if(!stream)return openCam();recording?processClip():start()};
other.onclick=()=>{if(recording||busy){clearInterval(timer);version++;controller?.abort();frames=[];busy=recording=false;retryAvailable=true;state();setRecognitionStatus('Đã hủy lượt vừa rồi','idle');say('Đã hủy.')}else if(upload)file.click();else reset()};
$('retry').onclick=()=>{if(busy)return;if(upload){if(url)processClip();else file.click()}else if(stream)start();else openCam()};
function showPredictions(result){
 const baseSentence=answer.trim();
 const labels=(result.suggestions??result.labels??[]).map(entry=>Array.isArray(entry)?{text:entry[0],score:Number(entry[1])}:{text:entry,score:null}).filter(item=>typeof item.text==='string'&&item.text.trim()).slice(0,5);
 if(!labels.length||(result.status&&result.status!=='ok')){const msg=result.status==='invalid_clip'?'Chưa phát hiện đủ chuyển động tay rõ ràng. Hãy đặt tay trong khung màu xanh và ghi lại.':'Chưa đủ chắc chắn. Hãy ký lại một lần nữa.';say(msg);setRecognitionStatus(msg,'error');return}
 $('options').replaceChildren();
 const choices=$('choices'),options=$('options');choices.hidden=false;choices.open=true;$('choiceTitle').textContent='Gợi ý nhận diện (Top '+labels.length+')';
 currentHistoryItem={predicted:labels[0].text,confirmed:'',time:new Date().toLocaleTimeString('vi-VN',{hour:'2-digit',minute:'2-digit'})};items.unshift(currentHistoryItem);items=items.slice(0,30);render();
 function select(index){const picked=labels[index].text;setAnswer(baseSentence?baseSentence+' '+picked:picked,true);$('rank').textContent='Hạng '+(index+1)+'/'+labels.length;Array.from(options.children).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)))}
 labels.forEach((item,i)=>{const button=document.createElement('button'),number=document.createElement('span'),label=document.createElement('span'),metric=document.createElement('span'),track=document.createElement('span'),fill=document.createElement('span');number.className='option-number';number.textContent=(i+1)+'.';label.className='option-label';label.textContent=item.text;metric.className='confidence';
  if(Number.isFinite(item.score)){const pct=Math.max(0,Math.min(100,item.score*100));track.className='confidence-track';fill.className='confidence-fill';fill.style.width=pct.toFixed(1)+'%';track.append(fill);metric.textContent=pct.toFixed(1)+'%'}else metric.textContent='';button.append(number,label,track,metric);button.onclick=()=>{window.speechSynthesis?.cancel();select(i);say('Đã chọn gợi ý '+(i+1)+'. Kiểm tra hoặc sửa nội dung rồi xác nhận đọc.')};options.append(button)});
 select(0);const detected=Number.isInteger(result.hands)?` · tay xuất hiện ${result.hands}/32 khung`:' ';setRecognitionStatus('Có '+labels.length+' gợi ý'+detected+' · kiểm tra chữ trước khi xác nhận','success');say('Đã nhận diện. Chọn gợi ý hoặc sửa chữ rồi xác nhận đọc.');
}
function setAnswer(text,keep=false){answer=text;$('answer').value=text;$('confirmRead').disabled=$('copy').disabled=!text.trim();if(!keep){$('choices').hidden=true;$('choices').open=false;$('options').replaceChildren()}}
$('answer').oninput=()=>{answer=$('answer').value;$('confirmRead').disabled=$('copy').disabled=!answer.trim()};
$('clearAnswer').onclick=()=>{setAnswer('');$('audioStatus').textContent='Âm thanh: Chưa phát';say('Đã bỏ nội dung đang chọn.')};
let currentAudio=null;function speak(text){if(currentAudio){currentAudio.pause();currentAudio=null}window.speechSynthesis?.cancel();const audio=new Audio('/tts?q='+encodeURIComponent(text));audio.playbackRate=+$('rate').value||1;currentAudio=audio;$('audioStatus').textContent='Âm thanh: Đang đọc “'+text+'”.';audio.onended=()=> $('audioStatus').textContent='Âm thanh: Đã đọc xong “'+text+'”.';audio.onerror=()=>{const synth=window.speechSynthesis,voice=synth?.getVoices().find(v=>v.lang.toLowerCase().startsWith('vi'));if(!voice){$('audioStatus').textContent='Âm thanh: Không phát được giọng đọc.';return}const u=new SpeechSynthesisUtterance(text);u.voice=voice;u.lang='vi-VN';u.rate=+$('rate').value;u.onend=()=> $('audioStatus').textContent='Âm thanh: Đã đọc xong “'+text+'”.';synth.speak(u)};audio.play().catch(()=>audio.onerror())}
window.speechSynthesis?.getVoices();
function render(){
 const list=$('list');list.replaceChildren();$('clear').disabled=!items.length;
 if(!items.length){const hint=document.createElement('div');hint.className='hint';hint.textContent='Các lượt nhận diện sẽ hiện ở đây.';list.append(hint);return}
 for(const row of items){const d=document.createElement('div');d.className='item';const body=document.createElement('div');body.className='history-copy';const pred=document.createElement('div'),confirmed=document.createElement('div'),time=document.createElement('time'),play=document.createElement('button');pred.className='history-pred';pred.textContent='Model: '+row.predicted;confirmed.className='history-confirmed';confirmed.textContent=row.confirmed?'Đã xác nhận: '+row.confirmed:'Chưa xác nhận';time.textContent=row.time;play.type='button';play.setAttribute('aria-label','Nghe nội dung lịch sử');play.innerHTML=icon('play');play.onclick=()=>speak(row.confirmed||row.predicted);body.append(pred,confirmed,time);d.append(body,play);list.append(d)}
}
$('clear').onclick=()=>{items=[];currentHistoryItem=null;setAnswer('');render();say('Đã xóa lịch sử phiên.')};
$('confirmRead').onclick=()=>{const text=$('answer').value.trim();if(!text)return;answer=text;if(!currentHistoryItem){currentHistoryItem={predicted:'Nhập thủ công',confirmed:'',time:new Date().toLocaleTimeString('vi-VN',{hour:'2-digit',minute:'2-digit'})};items.unshift(currentHistoryItem)}currentHistoryItem.confirmed=text;render();speak(text);say('Đã xác nhận nội dung “'+text+'”.');setRecognitionStatus('Đã xác nhận nội dung để đọc','success')};
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText(answer);say('Đã sao chép nội dung.')}catch{say('Hãy chọn văn bản và nhấn Ctrl+C.')}};
state();render();
