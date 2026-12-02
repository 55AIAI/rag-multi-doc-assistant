import {examples,search,chunkDocuments} from './retrieval.mjs';
const $=selector=>document.querySelector(selector);
let documents=structuredClone(examples),selected=new Set(documents.map(d=>d.id)),lastSources=[],sequence=0;
function element(tag,className,text){const node=document.createElement(tag);if(className)node.className=className;if(text!==undefined)node.textContent=text;return node;}
function announce(text){$('#notice').textContent=text;}
function pane(name){$('.workspace').dataset.pane=name;document.querySelectorAll('[data-pane]').forEach(n=>{if(n.tagName==='BUTTON')n.setAttribute('aria-pressed',String(n.dataset.pane===name));});}
document.querySelectorAll('button[data-pane]').forEach(button=>button.addEventListener('click',()=>pane(button.dataset.pane)));
function clearSources(){sequence++;lastSources=[];$('#source-count').textContent='0';$('#source-list').replaceChildren(element('p','hint','Выполните новый поиск, чтобы обновить источники.'));}
function renderDocuments(){
 $('#document-list').replaceChildren();$('#document-count').textContent=documents.length;$('#selection-count').textContent='Выбрано: '+selected.size;
 for(const doc of documents){
  const row=element('div','document'),checkbox=element('input');checkbox.type='checkbox';checkbox.checked=selected.has(doc.id);checkbox.setAttribute('aria-label','Искать в '+doc.name);
  checkbox.addEventListener('change',()=>{checkbox.checked?selected.add(doc.id):selected.delete(doc.id);renderDocuments();clearSources();announce('Область поиска изменилась. Задайте вопрос снова.');});
  const body=element('div','doc-body'),name=element('button','doc-name',doc.name);name.type='button';name.addEventListener('click',()=>{$('#preview-title').textContent=doc.name;$('#preview-text').textContent=doc.text;$('#document-preview').showModal();});
  body.append(name,element('small','',`${chunkDocuments([doc]).length} фрагм. · ${doc.text.length.toLocaleString('ru')} симв.`));
  const remove=element('button','remove-doc','×');remove.setAttribute('aria-label','Удалить '+doc.name);remove.addEventListener('click',()=>{documents=documents.filter(d=>d.id!==doc.id);selected.delete(doc.id);renderDocuments();clearSources();announce('Документ удалён из этой вкладки.');});
  row.append(checkbox,body,remove);$('#document-list').append(row);
 }
 $('#question-form button').disabled=!selected.size;
}
$('#close-preview').addEventListener('click',()=>$('#document-preview').close());
$('#source-limit').addEventListener('change',()=>{clearSources();announce('Число источников изменилось. Выполните новый поиск.');});
$('#files').addEventListener('change',async event=>{
 let added=0;const errors=[];
 for(const file of event.target.files){
  if(documents.length>=10){errors.push('Можно добавить не более 10 документов.');break;}
  if(!/\.(txt|csv|md)$/i.test(file.name)){errors.push(file.name+': поддерживаются TXT, CSV и MD.');continue;}
  if(file.size>1048576){errors.push(file.name+': размер больше 1 МБ.');continue;}
  try{
   const text=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
   if(!text.trim()||text.includes('\0')||text.length>100000)throw Error('invalid text');
   const id=crypto.randomUUID();documents.push({id,name:file.name,text});selected.add(id);added++;
  }catch{errors.push(file.name+': нужен непустой UTF-8 текст до 100 000 символов.');}
 }
 event.target.value='';renderDocuments();clearSources();announce([added?`Добавлено документов: ${added}.`:'',...errors].filter(Boolean).join(' '));
});
function showSources(sources){
 $('#source-list').replaceChildren();$('#source-count').textContent=sources.length;
 if(!sources.length)$('#source-list').append(element('p','hint','Совпадений в выбранных документах не найдено.'));
 for(const source of sources){
  const card=element('article','source-card');card.id='source-'+source.citation;
  const heading=element('div','source-heading');heading.append(element('span','source-number',source.citation),element('span','',source.filename));
  card.append(heading,element('p','source-text',source.text),element('small','',`Фрагмент ${source.chunkIndex+1} · BM25 ${source.score.toFixed(3)}`));$('#source-list').append(card);
 }
}
function ask(question){
 question=question.trim();if(!question||!selected.size)return;
 if($('#conversation .welcome'))$('#conversation').replaceChildren();
 const currentSequence=++sequence;
 const started=performance.now();lastSources=search(question,documents.filter(d=>selected.has(d.id)),Number($('#source-limit').value));const duration=performance.now()-started;
 $('#conversation').append(element('div','question-message',question));
 const answer=element('article','answer-message');answer.append(element('b','',lastSources.length?'Найденные фрагменты':'В документах нет совпадений'));
 if(lastSources.length){
  answer.append(element('p','','Это дословные выдержки, а не сгенерированный ответ. Проверьте, отвечают ли они на вопрос.'));
  for(const source of lastSources){
   const excerpt=element('div','excerpt'),button=element('button','citation',`[${source.citation}] ${source.filename}`);button.type='button';
   button.addEventListener('click',()=>{
    const card=$('#source-'+source.citation);
    if(!card||currentSequence!==sequence){announce('Этот фрагмент относится к предыдущему вопросу. Задайте его снова.');return;}
    pane('sources');document.querySelectorAll('.source-card').forEach(c=>c.classList.remove('highlight'));card.classList.add('highlight');card.scrollIntoView({block:'nearest'});
   });
   excerpt.append(button,element('blockquote','',source.text));answer.append(excerpt);
  }
 }else answer.append(element('p','','Нельзя сделать вывод по этим данным. Уточните слова вопроса или добавьте документ.'));
 answer.append(element('span','search-meta',`Найдено: ${lastSources.length} · ${duration.toFixed(1)} мс · BM25, без LLM`));$('#conversation').append(answer);showSources(lastSources);$('#question').value='';announce('');pane('chat');answer.scrollIntoView({block:'nearest'});
}
$('#question-form').addEventListener('submit',event=>{event.preventDefault();ask($('#question').value);});
document.querySelectorAll('.suggestions button').forEach(button=>button.addEventListener('click',()=>ask(button.textContent)));
$('#reset').addEventListener('click',()=>{if(!confirm('Сбросить документы и историю этой вкладки?'))return;location.reload();});
renderDocuments();
