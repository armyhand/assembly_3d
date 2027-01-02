// Render only local static report sources, with bundled KaTeX fonts and no network.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const katex=require('katex');
const [doc,target,preview]=process.argv.slice(2);
if (!target) throw new Error('node report/print.cjs source.html output.pdf [preview-directory]');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME || '/usr/bin/google-chrome',headless:true,args:['--disable-background-networking','--disable-gpu','--no-first-run','--no-default-browser-check']});
 try {
  const page=await browser.newPage({viewport:{width:940,height:1210}, deviceScaleFactor:1});
  await page.route(/https?:\/\//, r=>r.abort());
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('requestfailed',r=>errors.push('Failed '+r.url()));
  await page.goto(pathToFileURL(path.resolve(doc)).href, {waitUntil:'load'});
  await page.addStyleTag({url:pathToFileURL(require.resolve('katex/dist/katex.min.css')).href});
  const labels=await page.locator('[data-math]').evaluateAll(nodes=>nodes.map(n=>[n.textContent,n.dataset.math==='display']));
  const formulas=labels.map(([s,d])=>katex.renderToString(s,{displayMode:d,throwOnError:true,trust:false,strict:false}));
  await page.locator('[data-math]').evaluateAll((nodes,result)=>nodes.forEach((n,i)=>n.innerHTML=result[i]),formulas);
  await page.emulateMedia({media:'print'});
  await page.evaluate(()=>document.fonts.ready);
  const audit=await page.evaluate(async()=>{
    const sheets=[...document.querySelectorAll('.sheet')], problems=[];
    for(const img of document.images){if(!img.complete||!img.naturalWidth)problems.push('unreadable image '+img.src)}
    for(const a of document.links){if(a.hash && a.getAttribute('href').startsWith('#')&&!document.getElementById(a.hash.slice(1))) problems.push('bad anchor '+a.hash)}
    const layout=[];
    for(const [i,sheet] of sheets.entries()){
      const parent=sheet.getBoundingClientRect(),foot=sheet.querySelector('.btm'),body=sheet.querySelector('.body');
      const wanted=parseFloat(getComputedStyle(sheet).paddingBottom);
      let bottom=parent.bottom-wanted-foot.getBoundingClientRect().height;
      const remaining=()=>bottom-body.getBoundingClientRect().bottom;
      let size=parseFloat(getComputedStyle(body).fontSize);
      if(!sheet.classList.contains('cover')){
        while(remaining()<13&&size>12.08){size-=0.08;body.style.fontSize=size+'px';}
      }
      await document.fonts.ready;
      const left=body.getBoundingClientRect().left, right=body.getBoundingClientRect().right;
      for(const x of body.querySelectorAll('table,pre,figure,code,.katex-display,.katex-html,img,svg')){
        const bx=x.getBoundingClientRect();
        if(bx.left < left-2 || bx.right>right+2 || x.scrollWidth>x.clientWidth+3 && x.clientWidth>0)problems.push(`width p${i+1} ${x.tagName} ${x.textContent.slice(0,26)}`)
      }
      if(remaining()<10)problems.push(`overflow p${i+1} by ${Math.round(13-remaining())}px`);
      layout.push({page:i+1,name:sheet.id,pt:+(size*.75).toFixed(2),free_mm:+(remaining()*25.4/96).toFixed(1)});
    }
    return {pages:sheets.length,layout,problems};
  });
  audit.problems.push(...errors);audit.formulas=labels.length;
  console.log(JSON.stringify(audit,null,2));
  fs.writeFileSync(doc+'.check.json', JSON.stringify(audit,null,2));
  if(preview){fs.mkdirSync(preview,{recursive:true});for(let i=0;i<audit.pages;i++)await page.locator('.sheet').nth(i).screenshot({path:path.join(preview,String(i+1).padStart(2,'0')+'.png')})}
  if(audit.problems.length)throw Error('Fix print layout before issuing a report');
  await page.pdf({path:target,printBackground:true,preferCSSPageSize:true,tagged:true,outline:true,displayHeaderFooter:false});
 } finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
