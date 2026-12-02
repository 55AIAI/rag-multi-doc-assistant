export const examples = [
  {id:'returns',name:'Правила магазина.txt',text:'Демонстрационные правила магазина Aurora.\n\nСрок возврата — 21 день после доставки. Товар должен быть неиспользованным, с сохранённой упаковкой. Для возврата нужен номер заказа.\n\nГарантия на настольную лампу Aurora — 24 месяца с даты покупки. Гарантийный случай проверяет оператор.'},
  {id:'delivery',name:'Доставка и поддержка.txt',text:'Демонстрационная инструкция Aurora.\n\nДоставка занимает от 3 до 5 рабочих дней. Трек-номер появляется после передачи заказа перевозчику.\n\nПоддержка работает по будням с 09:00 до 17:00 UTC. В выходные обращения регистрируются и обрабатываются в следующий рабочий день.'},
  {id:'product',name:'Aurora product guide.txt',text:'Synthetic product guide. The Aurora desk lamp has three brightness settings and a USB-C power input.\n\nThe lamp warranty lasts 24 months from the purchase date. Never immerse the lamp in water. This document does not contain pricing or stock information.'}
];
const stop = new Set('а и в во на из с со по к от до за не но или для о у это как какой какая какие когда сколько что ли the a an is are was what how when who does do of to in on for and or with'.split(' '));
export function tokenize(text){return (text.normalize('NFKC').toLocaleLowerCase().match(/[\p{L}\p{N}]+/gu)||[]).filter(t=>!stop.has(t));}
export function chunkDocuments(documents){
  return documents.flatMap(doc=>{
    const chunks=[];
    for(let start=0;start<doc.text.length;start+=750){
      const end=Math.min(start+900,doc.text.length),text=doc.text.slice(start,end).trim();
      if(text)chunks.push({documentId:doc.id,filename:doc.name,chunkIndex:chunks.length,text});
      if(end===doc.text.length)break;
    }
    return chunks;
  });
}
export function search(query,documents,limit=3){
  const terms=[...new Set(tokenize(query))],chunks=chunkDocuments(documents);
  if(!terms.length||!chunks.length)return [];
  const tokenLists=chunks.map(c=>tokenize(c.text)),average=tokenLists.reduce((sum,t)=>sum+t.length,0)/chunks.length||1;
  const frequency=new Map(terms.map(term=>[term,tokenLists.filter(tokens=>tokens.includes(term)).length]));
  return chunks.map((chunk,index)=>{
    const tokens=tokenLists[index];let score=0;
    for(const term of terms){
      const count=tokens.filter(t=>t===term).length;if(!count)continue;
      const df=frequency.get(term),idf=Math.log(1+(chunks.length-df+0.5)/(df+0.5));
      score+=idf*(count*2.2)/(count+1.2*(0.25+0.75*tokens.length/average));
    }
    return {...chunk,score};
  }).filter(c=>c.score>0).sort((a,b)=>b.score-a.score||a.filename.localeCompare(b.filename)||a.chunkIndex-b.chunkIndex).slice(0,limit).map((c,i)=>({...c,citation:i+1}));
}
