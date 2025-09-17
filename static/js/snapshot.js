async function startCamera(){
  const video = document.getElementById('video');
  try{
    const stream = await navigator.mediaDevices.getUserMedia({video:true, audio:false});
    video.srcObject = stream;
    await video.play();
    return video;
  }catch(e){
    alert('Não foi possível acessar a câmera: '+e.message);
    throw e;
  }
}

async function sendSnapshotToServer(){
  const video = document.getElementById('video');
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise(res=>canvas.toBlob(res,'image/jpeg',0.9));
  const form = new FormData();
  form.append('image', blob, 'snap.jpg');
  try{
    const resp = await fetch('/api/infer', {method:'POST', body: form});
    if(!resp.ok){
      const err = await resp.text();
      document.getElementById('result').innerText = 'Server error: '+err;
      return;
    }
    const data = await resp.json();
    document.getElementById('result').innerText = JSON.stringify(data, null, 2);
    drawDetections(data.detections || []);
  }catch(e){
    document.getElementById('result').innerText = 'Request error: '+e.message;
  }
}

async function preloadModel(){
  const btn = document.getElementById('load-model-btn');
  const status = document.getElementById('model-status');
  btn.disabled = true;
  status.innerText = 'modelo: carregando...';
  try{
    const resp = await fetch('/load_model', {method:'POST'});
    if(!resp.ok){
      const txt = await resp.text();
      status.innerText = 'erro ao carregar: '+txt;
      btn.disabled = false;
      return;
    }
    const j = await resp.json();
    if(j.status === 'loaded'){
      status.innerText = 'modelo: carregado (CPU)';
      document.getElementById('snap-btn').disabled = false;
    }else{
      status.innerText = 'modelo: resposta inesperada';
      btn.disabled = false;
    }
  }catch(e){
    status.innerText = 'erro: '+e.message;
    btn.disabled = false;
  }
}

function drawDetections(dets){
  const overlay = document.getElementById('overlay');
  const ctx = overlay.getContext('2d');
  overlay.width = document.getElementById('video').videoWidth || 640;
  overlay.height = document.getElementById('video').videoHeight || 480;
  // clear
  ctx.clearRect(0,0,overlay.width, overlay.height);
  ctx.lineWidth = 3;
  ctx.font = '16px Arial';
  dets.forEach(d=>{
    const x = d.x1, y = d.y1, w = d.x2 - d.x1, h = d.y2 - d.y1;
    ctx.strokeStyle = 'red';
    ctx.strokeRect(x,y,w,h);
    ctx.fillStyle = 'red';
    const label = `${d.class_name} ${ (d.conf||0).toFixed(2)}`;
    ctx.fillText(label, x, Math.max(10, y-5));
  });
}

(async function(){
  const video = await startCamera();
  document.getElementById('snap-btn').addEventListener('click', sendSnapshotToServer);
  document.getElementById('load-model-btn').addEventListener('click', preloadModel);
})();
