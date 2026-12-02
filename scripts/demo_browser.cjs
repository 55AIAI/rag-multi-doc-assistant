const {chromium,expect}=require('playwright/test');
const fs=require('node:fs'),path=require('node:path');
const output=process.env.QA_OUTPUT||'runtime/demo-qa';fs.mkdirSync(output,{recursive:true});
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 const context=await browser.newContext({viewport:{width:1536,height:1000}}),page=await context.newPage(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 try{
  await page.goto(process.env.DEMO_URL||'http://127.0.0.1:5090/');
  await expect(page).toHaveTitle('Multi-Document RAG · Demo');
  await expect(page.locator('.mode-banner')).toContainText('без генерации LLM');
  await expect(page.locator('.document')).toHaveCount(3);
  await page.getByRole('button',{name:'Какой срок возврата?',exact:true}).click();
  await expect(page.locator('.answer-message').last()).toContainText('21 день');
  await expect(page.locator('.source-card')).toHaveCount(1);
  await page.locator('.citation').first().click();await expect(page.locator('.source-card.highlight')).toBeVisible();
  await page.getByLabel('Искать в Правила магазина.txt',{exact:true}).uncheck();
  await page.getByLabel('Вопрос к выбранным документам').fill('гарантия');await page.getByRole('button',{name:'Найти',exact:true}).click();
  await expect(page.locator('.answer-message').last()).toContainText('Нельзя сделать вывод');
  await page.getByLabel('Добавить документы').setInputFiles({name:'custom-notes.txt',mimeType:'text/plain',buffer:Buffer.from('The release codename is Zephyr.\nThe synthetic launch is Friday.\n<img src=x onerror=alert(1)>')});
  await expect(page.locator('.document')).toHaveCount(4);
  await page.getByLabel('Вопрос к выбранным документам').fill('Zephyr');await page.getByRole('button',{name:'Найти',exact:true}).click();
  await expect(page.locator('.answer-message').last()).toContainText('The release codename is Zephyr.');
  await expect(page.locator('img')).toHaveCount(0);
  await page.getByRole('button',{name:'custom-notes.txt',exact:true}).click();
  await expect(page.getByRole('dialog')).toContainText('Zephyr');await page.keyboard.press('Escape');await expect(page.getByRole('dialog')).not.toBeVisible();
  await page.screenshot({path:path.join(output,'desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});
  await page.getByRole('button',{name:'Источники',exact:true}).click();await expect(page.locator('.source-card')).toBeVisible();
  if(!await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))throw Error('Mobile overflow');
  await page.screenshot({path:path.join(output,'mobile.png'),fullPage:true});
  await page.getByRole('button',{name:'Документы',exact:true}).click();await page.getByRole('button',{name:'Удалить custom-notes.txt',exact:true}).click();await expect(page.locator('.document')).toHaveCount(3);
  if(errors.length)throw Error(JSON.stringify(errors));
  const result={passed:true,url:page.url(),viewports:['1536x1000','390x844'],checks:['sample question','source reference','document filter','no-match refusal','UTF-8 upload','literal HTML','document preview','mobile sources','delete document'],consoleErrors:errors};
  fs.writeFileSync(path.join(output,'result.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
 }catch(e){await page.screenshot({path:path.join(output,'failure.png'),fullPage:true});console.error(e);process.exitCode=1}finally{await browser.close()}
})();
