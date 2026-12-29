// Run from project root with Node 24. Replays local-search display without a provider.
import assert from "node:assert/strict";
import { createReadStream, mkdirSync, writeFileSync, readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { focusResult } from "../web/src/focusQuote.ts";

const root = "data/independent/";
const run = process.argv[2] ?? "contextual";
assert.match(run, /^[a-z0-9_-]+$/i);
const previous = process.argv[3] ?? "guarded";
assert.match(previous, /^[a-z0-9_-]+$/i);
const out = root + run + "/";
mkdirSync(out, {recursive:true});
function lines(file) {
  return createInterface({input:createReadStream(root + file + ".jsonl"),crlfDelay:Infinity})[Symbol.asyncIterator]();
}
const before = lines(previous), after = lines(run);
const stats = {}, csv = [["Dataset","ID","Question","Window before","Window after","Display before","Display after","First quote before","First quote after"]];
const baseline = JSON.parse(readFileSync(root+previous+".manifest.json"));
const current = JSON.parse(readFileSync(root+run+".manifest.json"));
for (const [key,value] of Object.entries(baseline)) {
  if (["ranking.py","contextual.py"].includes(key)) continue;
  assert.equal(current[key], value, key);
}
let group = 0;
for await (const input of lines("cases")) {
  const [docs,questions] = JSON.parse(input);
  const collection = docs.length === 1 ? "QASPER" : "HotpotQA";
  const book = new Map(docs.map(([id,title,pages])=>[id,{title,pages}]));
  const batches = [];
  for(const it of [before,after]) {
    const [i,batch] = JSON.parse((await it.next()).value);
    assert.equal(i,group);
    assert.equal(batch.length,questions.length);
    batches.push(batch);
  }
  group++;
  for(const [index,[id,question,kind,refs]] of questions.entries()) {
    const counts = stats[collection] ??= {total:0,gained:0,lost:0};
    counts.total++;
    const results = batches.map((batch,version)=>{
      const [uid,cat,n,ranks,spans,focus] = batch[index];
      assert.equal(uid,id);
      assert.equal(cat,kind);
      if(version) assert.equal(focus.length,n);
      const citations = spans.slice(0,n).map(([paper_id,page,start,len],i)=>{
        const {title,pages} = book.get(paper_id);
        const quote = Array.from(pages[page-1]).slice(start,start+len).join("");
        assert.ok(quote && (!focus?.[i] || quote.includes(focus[i])));
        return {paper_id,page,title,quote,focus:focus?.[i],verified:true,n:i+1};
      });
      const text = "Matching passages "+citations.map(c=>"["+c.n+"]").join(" ");
      const shown = focusResult({question,answer:{citations,text}}).answer.citations;
      const increment = (key,value)=>{const name = (version?"after_":"before_")+key; counts[name]=(counts[name]??0)+Number(value);};
      const complete = ranks.some(rs=>rs.every(r=>r>0 && r<=n));
      const matches = ([k,units,evidence],c) => c.paper_id===k && units.includes(c.page) &&
        (c.quote.includes(evidence) || (collection==="QASPER" && evidence.includes(c.quote) && c.quote.trim().length>=25));
      const covers = list => refs.some(set=>set.every(ref=>list.some(c=>matches(ref,c))));
      const display = covers(shown);
      increment("full",complete);
      increment("display",display);
      increment("display3",covers(shown.slice(0,3)));
      increment("firstRelevant",refs.some(set=>set.some(ref=>shown.length && matches(ref,shown[0]))));
      increment("quotes",shown.length);
      increment("characters",shown.reduce((n,c)=>n+c.quote.length,0));
      increment("overLimit",shown.filter(c=>Array.from(c.quote).length>310).length);
      increment("serverFocus",citations.filter(c=>c.focus).length);
      shown.forEach((c,i)=>assert.ok(c.quote && citations[i].quote.includes(c.quote)));
      return {complete,display,first:shown[0]?.quote??""};
    });
    const [a,b]=results;
    counts.gained+=Number(!a.complete && b.complete);
    counts.lost+=Number(a.complete && !b.complete);
    csv.push([collection,id,question,a.complete,b.complete,a.display,b.display,a.first,b.first]);
  }
}
assert.equal(csv.length,10001);
for(const it of [before,after]) assert.ok((await it.next()).done);
writeFileSync(out+"display.json",JSON.stringify(stats,null,2));
writeFileSync(out+"display.csv",csv.map(row=>row.map(v=>'"'+String(v).replace(/^[=+@-]/,"'$&").replaceAll('"','""')+'"').join(",")).join("\r\n"));
console.log(stats);
