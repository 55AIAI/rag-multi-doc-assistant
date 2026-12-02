import test from 'node:test';
import assert from 'node:assert/strict';
import {examples,search,chunkDocuments} from './retrieval.mjs';
test('Russian and English queries find the actual document text',()=>{
 assert.equal(search('Какой срок возврата?',examples)[0].documentId,'returns');
 assert.equal(search('Когда работает поддержка?',examples)[0].documentId,'delivery');
 assert.equal(search('USB-C brightness',examples)[0].documentId,'product');
});
test('unrelated words do not produce a fabricated answer',()=>{
 assert.deepEqual(search('космонавт астероид',examples),[]);
 assert.deepEqual(search('  ',examples),[]);
});
test('scope and limit are enforced and citations follow rank',()=>{
 assert.deepEqual(search('гарантия',examples.filter(d=>d.id==='delivery')),[]);
 const sources=search('warranty lamp',examples,1);
 assert.equal(sources.length,1);assert.equal(sources[0].citation,1);assert(sources[0].score>0);
 assert(examples.find(d=>d.id===sources[0].documentId).text.includes(sources[0].text));
});
test('long documents are chunked with overlap and original text is preserved',()=>{
 const text='abc '.repeat(600),chunks=chunkDocuments([{id:'x',name:'x.txt',text}]);
 assert(chunks.length>1);assert(chunks.every(c=>c.text.length<=900&&text.includes(c.text)));
 assert.equal(chunks[1].chunkIndex,1);
});
