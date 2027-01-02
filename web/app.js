'use strict'
const $=id=>document.getElementById(id)
const languages={all_zh:'中文',en:'英文',all_ja:'日文',all_yue:'粤语',all_ko:'韩文',zh:'中英混合',ja:'日英混合',yue:'粤英混合',ko:'韩英混合',auto:'多语种混合',auto_yue:'多语种混合（粤语）'}
for(const id of ['promptLang','targetLang'])for(const [key,name] of Object.entries(languages)) $(id).add(new Option(name,key))
for(const [id,name,min,max,step,area='basic'] of [
 ['speed','语速',.6,1.65,.05],['pause','段间停顿（秒）',.01,1,.01],['topK','Top K',1,100,1],['topP','Top P',0,1,.01],['temperature','温度',0,1,.01],['repetition','重复惩罚',0,2,.01],['cfg','CFG',0,2,.05,'diffusion'],
 ['ditFront','前置层数',-1,21,1,'cache'],['ditThreshold','漂移阈值',0,1e308,'any','cache'],['ditWarmup','预热步数',0,32,1,'cache'],['ditDownsample','降采样',1,1000,1,'cache']
]){
 const label=document.createElement('label'),field=document.createElement('input')
 label.textContent=name
 Object.assign(field,{id,type:'number',min,max,step,required:true})
 label.append(field)
 $(area).append(label)
}
let defaults={},busy=false,clip,lastSeed,recorder
function message(text,error=false){
 $('status').textContent=text
 $('status').classList.toggle('error',error)
}
function adjust(){
 const v5=$('version').value==='v5turbo',trt=$('backend').value==='tensorrt'
 if(trt&&!v5){$('version').value='v5turbo';return adjust()}
 if(!v5)$('profile').value='standard'
 if(trt&&$('profile').value==='standard')$('profile').value='fp16'
 $('profile').disabled=!v5
 if(v5)$('refFree').checked=false
 $('refFree').disabled=v5
 $('extra').disabled=v5
 for(const el of document.querySelectorAll('#diffusion input,#diffusion select'))el.disabled=!v5
 for(const el of document.querySelectorAll('#cache input,#cache select'))el.disabled=!v5||+$('steps').value<16
 const notes=[]
 if($('lowMemory').checked)notes.push('按阶段释放会话，以降低内存占用。')
 if(trt||$('backend').value==='cuda')notes.push('CUDA 13 版需另装 NVIDIA 驱动、CUDA 13 和 cuDNN 9。')
 if(trt)notes.push('还需 TensorRT 10，首次构建引擎可能耗时较长。')
 if($('profile').value!=='standard')notes.push('原版融合图可用 gsv-download --version v5turbo --native '+$('profile').value+' 补齐。专用模型需单独转换。')
 $('modeNote').textContent=notes.join('')||'首次合成自动加载，切换模型时释放旧会话。'
}
function fill(values){
 for(const [id,v] of Object.entries(values)){
  const el=$(id)
  if(!el)continue
  if(typeof v==='boolean')el.checked=v
  else el.value=v
 }
 adjust()
}
function options(){
 const data={}
 for(const [id,v] of Object.entries(defaults)){
  const el=$(id)
  if(!el)throw Error('缺少参数 '+id)
  if(!el.checkValidity()||typeof v==='number'&&!el.value) {el.reportValidity();throw Error('请检查参数 '+id)}
  data[id]=typeof v==='boolean'?el.checked:typeof v==='number'?Number(el.value):el.value
 }
 return data
}
async function request(path,body){
 const res=await fetch(path,{method:body===undefined?'GET':'POST',headers:{'X-GSV-Client':'1'},body})
 if(!res.ok)throw Error((await res.json().catch(()=>({}))).error||(res.status===429?'引擎正在工作':'请求失败 '+res.status))
 return res
}
function cacheStatus(last){
 if(!last)return '暂无数据'
 if(!last.evaluations)return '未启用'
 if(!last.cacheEligible)return '无可复用步骤'
 return '命中 '+last.cacheHits+'/'+last.cacheEligible+' · 最低漂移 '+last.cacheMinDrift.toPrecision(4)+' · 阈值 '+last.cacheThreshold
}
let reading=false
async function refresh(init=false){
 if(reading)return
 reading=true
 try{
  const s=await (await request('/status')).json(),d=s.device,m=s.model,l=s.last
  $('online').textContent=({empty:'服务就绪',loading:'加载中',ready:'已加载',running:'推理中'})[s.state]||s.state
  $('resident').textContent=m?m.modelId+' · '+m.version:'未加载'
  $('sessions').textContent=m?m.backend+' · '+m.profile+' · '+s.sessions+' 个会话':'等待加载'
  $('device').textContent=d.gpu||d.cpu||'CPU'
  $('cpu').textContent=(d.gpu&&d.cpu?d.cpu+' · ':'')+'ORT '+d.ort
  $('memory').textContent=d.rssMiB!=null?'进程 '+d.rssMiB+' MiB':'进程内存不可用'
  $('vram').textContent=d.gpuUsedMiB!=null?'GPU 0 显存 '+d.gpuUsedMiB+' / '+d.gpuTotalMiB+' MiB':'显存监测不可用'
  $('cacheStatus').textContent='上次 DiT 缓存 · '+cacheStatus(l)
  $('latency').textContent=l?l.latencyMs.toFixed(0)+' ms · '+l.speed.toFixed(2)+'×':'—'
  $('rtf').textContent=l?'RTF '+l.rtf.toFixed(3)+(l.referenceHit?' · 参考命中':''):'—'
  if(init){
   $('modelId').replaceChildren(...s.models.map(id=>new Option(id,id)))
   if(m)fill(s.requested||m)
  }
  if(busy&&s.state==='running'){
   $('progress').value=Math.max($('progress').value,s.progress/100)
   message('合成总进度约 '+Math.round($('progress').value*100)+'% · 已执行 '+s.calls+' 次计算图')
  }
 }catch(e){$('online').textContent='连接中断'}finally{reading=false}
}
function pieces(text, marks, protectDecimal = false) {
  const result = []
  let part = ''
  for (let i = 0; i < text.length; i++) {
    const char = text[i]
    part += char
    if (protectDecimal && char === '.' && /\d/.test(text[i - 1]) && /\d/.test(text[i + 1])) continue
    if (marks.includes(char)) {
      result.push(part)
      part = ''
    }
  }
  if (part) result.push(part)
  return result
}

function cutLine(line, mode) {
  if (!line || mode === 'none') return [line]
  if (mode === 'zh') return line.split('。')
  if (mode === 'en') return line.replace(/^\.+|\.+$/gu, '').split(/(?<!\d)\.(?!\d)/u)
  if (mode === 'punctuation') return pieces(line, ',.;?!、，。？！：…', true)
  const marks = '，。？！,.?!~:：—…'
  let normalized = line.replaceAll('……', '。').replaceAll('——', '，')
  if (!marks.includes(normalized.at(-1))) normalized += '。'
  const parts = pieces(normalized, marks)
  const result = []
  if (mode === 'four') {
    // As in cut1, fold the last group into the preceding four sentences.
    if (parts.length <= 4) return [line]
    let i = 0
    for (; i + 8 < parts.length; i += 4) result.push(parts.slice(i, i + 4).join(''))
    result.push(parts.slice(i).join(''))
  } else {
    if (parts.length < 2) return [line]
    let group = ''
    for (const piece of parts) {
      group += piece
      if (Array.from(group).length > 50) {
        result.push(group)
        group = ''
      }
    }
    if (group) result.push(group)
    if (result.length > 1 && Array.from(result.at(-1)).length < 50) {
      const tail = result.pop()
      result[result.length - 1] += tail
    }
  }
  return result
}

// Synthesis always uses explicit newlines. Only the preview tool calls cutLine.
function splitText(text, mode = 'none') {
  return text.split(/\r?\n/).flatMap(line => cutLine(line, mode))
    .map(line => line.trim()).filter(line => /[\p{L}\p{N}]/u.test(line))
}

function setAudio(id,blob){
 const player=$(id)
 if(player.src)URL.revokeObjectURL(player.src)
 player.removeAttribute('src')
 player.hidden=!blob
 if(blob)player.src=URL.createObjectURL(blob)
}
function selectClip(file){
 clip=file
 $('fileName').textContent=file?.name||'拖入或选择参考音频'
 setAudio('preview',file)
}
async function wav(file){
 if(!file||file.size>50*1024*1024)throw Error('请选择不超过 50 MiB 的参考音频')
 const ctx=new AudioContext({sampleRate:48000})
 try{
  const pcm=await ctx.decodeAudioData(await file.arrayBuffer())
  if(pcm.duration<3||pcm.duration>10)throw Error('参考音频需为 3–10 秒')
  const n=pcm.length,b=new ArrayBuffer(44+n*2),v=new DataView(b)
  const tag=(at,s)=>[...s].forEach((c,i)=>v.setUint8(at+i,c.charCodeAt(0)))
  tag(0,'RIFF');tag(8,'WAVEfmt ');tag(36,'data')
  for(const [i,x] of [[4,36+n*2],[16,16],[24,pcm.sampleRate],[28,2*pcm.sampleRate],[40,n*2]])v.setUint32(i,x,true)
  for(const [i,x] of [[20,1],[22,1],[32,2],[34,16]])v.setUint16(i,x,true)
  const channels=Array.from({length:pcm.numberOfChannels},(_,i)=>pcm.getChannelData(i))
  for(let i=0;i<n;i++){
   let y=0
   for(const x of channels)y+=x[i]
   v.setInt16(44+2*i,Math.round(32767*Math.max(-1,Math.min(1,y/channels.length))),true)
  }
  return new Blob([b],{type:'audio/wav'})
 }finally{await ctx.close()}
}
function setBusy(state){
 busy=state
 for(const id of ['load','unload','generate','record','reset'])$(id).disabled=state
 $('stop').disabled=!state
}
let stopped=false
async function perform(action){
 if(busy||recorder||!defaults.version)return
 setBusy(true)
 stopped=false
 if(action==='generate')$('progress').value=0
 else $('progress').removeAttribute('value')
 message(action==='generate'?'准备参考音频…':action==='load'?'加载模型…':'卸载模型…')
 try{
  if(action==='generate'){
   const o=options(),data=new FormData()
   if(!o.text.trim())throw Error('请填写合成文本')
   if(o.version==='v5turbo'&&!o.prompt.trim())throw Error('v5turbo 需要参考文本')
   if(!clip)throw Error('请选择参考音频')
   const extra=o.version==='v2ProPlus'?[...$('extra').files]:[]
   if(extra.length>16)throw Error('辅助参考音频最多 16 段')
   data.append('options',JSON.stringify(o))
   data.append('reference',await wav(clip),'ref.wav')
   for(const f of extra)data.append('extra',await wav(f),'extra.wav')
   if(stopped)throw Error('已停止')
   message('正在合成…')
   const res=await request('/synthesize',data)
   const blob=await res.blob()
   setAudio('result',blob)
   $('download').href=$('result').src
   $('download').hidden=false
   lastSeed=res.headers.get('X-Seed')
   $('useSeed').disabled=false
   $('resultInfo').textContent=res.headers.get('X-Sample-Rate')/1000+' kHz · 种子 '+lastSeed+
    (res.headers.get('X-Reused')==='1'?' · 已复用语义':'')
   message('合成完成')
  }else{
   const data={}
   for(const k of ['modelId','version','backend','profile','lowMemory'])data[k]=$(k).type==='checkbox'?$(k).checked:$(k).value
   await request('/model/'+action,JSON.stringify(data))
   message(action==='load'?'已加载，语种相关资源按需初始化':'模型已卸载')
  }
  $('progress').value=1
 }catch(e){message(stopped?'已停止':e.message,!stopped);$('progress').value=0}
 finally{setBusy(false);await refresh()}
}
$('record').onclick=async()=>{
 if(recorder){recorder.stop();return}
 let stream
 try{
  stream=await navigator.mediaDevices.getUserMedia({audio:true})
  const r=new MediaRecorder(stream),parts=[]
  recorder=r
  $('record').textContent='停止录音'
  $('generate').disabled=true
  r.ondataavailable=e=>parts.push(e.data)
  r.onstop=()=>{
   stream.getTracks().forEach(t=>t.stop())
   $('record').textContent='录音'
   $('generate').disabled=false
   recorder=null
   selectClip(new File(parts,'麦克风录音',{type:r.mimeType}))
  }
  r.start()
  setTimeout(()=>{if(r.state==='recording')r.stop()},9700)
 }catch(e){stream?.getTracks().forEach(t=>t.stop());recorder=null;$('generate').disabled=false;$('record').textContent='录音';message(e.message,true)}
}
$('reference').onchange=e=>selectClip(e.target.files[0])
$('remove').onclick=()=>{$('reference').value='';$('extra').value='';selectClip()}
$('useSeed').onclick=()=>{$('seed').value=lastSeed}
$('split').onclick=()=>{$('manual').hidden=false;$('splitResult').value=splitText($('text').value,$('cut').value).join('\n')}
$('dismiss').onclick=()=>{$('manual').hidden=true}
$('text').oninput=()=>{$('count').textContent=Array.from($('text').value).length+' 字'}
$('clear').onclick=()=>{$('text').value='';$('text').oninput()}
$('apply').onclick=()=>{$('text').value=$('splitResult').value;$('text').oninput();$('dismiss').click()}
$('reset').onclick=()=>fill({...defaults,text:$('text').value,prompt:$('prompt').value})
$('stop').onclick=async()=>{stopped=true;try{await request('/cancel','')}catch(e){message(e.message,true)}}
for(const id of ['load','unload','generate'])$(id).onclick=()=>perform(id)
for(const id of ['version','backend','profile','steps','lowMemory'])$(id).onchange=()=>{
 if(id==='version'&&$('version').value==='v2ProPlus'&&$('backend').value==='tensorrt')$('backend').value='cuda'
 adjust()
}
document.onkeydown=e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))$('generate').click()}
async function init(){
 defaults=await (await request('/defaults')).json()
 fill(defaults)
 await refresh(true)
 setInterval(()=>refresh(),600)
}
init().catch(e=>message(e.message,true))
