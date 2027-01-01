// Point GSV_URL at a local gsv-server with an optional --model-dir voice=PATH.
const {chromium} = require('playwright-core')
const assert = require('node:assert/strict')
;(async()=>{
 const browser=await chromium.launch({executablePath:process.env.GSV_BROWSER,headless:true})
 try{
 const p=await browser.newPage({viewport:{width:1366,height:930}})
 const errors=[]
 p.on('pageerror',e=>errors.push(e.message))
 p.setDefaultTimeout(30000)
 await p.goto(process.env.GSV_URL || 'http://127.0.0.1:9880/')
 await p.waitForFunction(()=>document.querySelector('#online').innerText==='服务就绪')
 assert.deepEqual(await p.evaluate(async()=>Object.keys(await (await fetch('/defaults')).json()).filter(k=>!document.getElementById(k))),[])
 const status=()=>p.evaluate(async()=>await(await fetch('/status',{headers:{'X-GSV-Client':'1'}})).json())
 await p.selectOption('#version','v5turbo')
 if(process.env.GSV_VOICE)await p.selectOption('#modelId',process.env.GSV_VOICE)
 await p.selectOption('#backend',process.env.GSV_BACKEND||'cpu')
 if(process.env.GSV_PROFILE)await p.selectOption('#profile',process.env.GSV_PROFILE)
 await p.selectOption('#steps','8')
 await p.fill('#text','你好。今天天气很好。')
 await p.selectOption('#cut','zh')
 await p.click('#split')
 assert.match(await p.inputValue('#splitResult'),/\n/)
 await p.click('#dismiss')
 await p.fill('#prompt',process.env.GSV_TRANSCRIPT)
 await p.selectOption('#promptLang','en')
 await p.setInputFiles('#reference',process.env.GSV_REFERENCE)
 await p.fill('#seed','5213')
 async function run(id,path){
  const response=p.waitForResponse(r=>r.url().endsWith(path),{timeout:300000})
  await p.click('#'+id)
  const r=await response
  if(!r.ok())throw Error(r.status()+' '+await r.text())
  await p.waitForFunction(()=>!document.querySelector('#generate').disabled)
  return r
 }
 await run('load','/model/load')
 let info=await status()
 assert.equal(info.model.version,'v5turbo')
 assert.equal(info.model.modelId,process.env.GSV_VOICE||'default')
 for(let i=0;i<2;i++){
  const r=await run('generate','/synthesize')
  assert.equal(r.headers()['x-sample-rate'],'48000')
  assert.equal(r.headers()['x-seed'],'5213')
  assert.ok((await r.body()).length>1000)
  info=await status()
  assert.equal(info.last.referenceHit,!!i)
  console.log(info.model,info.last)
 }
 await p.locator('#download').waitFor()
 await p.screenshot({path:'build/console.png',fullPage:true})
 await p.setViewportSize({width:375,height:810})
 assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),375)
 await run('unload','/model/unload')
 assert.equal((await status()).sessions,0)
 assert.deepEqual(errors,[])
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
