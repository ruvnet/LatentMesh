/* Usage: node evidence_verify.cjs evidence.json routing-outcomes.json.gz result.json */
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const crypto = require('node:crypto')
const { gunzipSync } = require('node:zlib')
const { VectorDb } = require('@ruvector/core')
const [documents, outcomes, destination] = process.argv.slice(2)
const anchors = {
  P1412: 'speaks?|spoke|fluent in|native language (?:is|was)',
  P27: 'citizen of|citizenship of|national of',
  P407: '(?:written|published|sung|broadcast) in',
  P17: '(?:located|situated|city|village|town|municipality) in',
  P159: 'headquartered in|headquarters in|based in',
  P495: 'originated in|manufactured in|produced in',
  P19: 'born in', P20: 'died in', P1303: 'plays?|played',
  P641: 'plays?|played|competes in', P1376: 'capital of',
  P449: 'aired on|broadcast on', P50: 'written by|authored by',
  P47: 'borders|bordered by', P127: 'owned by', P179: 'part of',
  P364: 'filmed in|original language (?:is|was)', P171: 'genus',
  P30: 'continent of', P937: 'worked in', P140: 'converted to',
  P840: 'set in', P1001: 'jurisdiction of', P156: 'followed by'
}
const stop = new Set('an the of to in on at for and it is was as by from with has he she that his her this are be which'.split(' '))
const sha = s => crypto.createHash('sha256').update(s).digest('hex')
function embedding(qid, body) {
  const v = new Float32Array(256)
  function add(s, weight) {
    const h = crypto.createHash('sha256').update(s).digest()
    v[h[0]] += (h[1] & 1 ? 1 : -1) * weight
  }
  for (let i=0; i<8; i++) add(qid + '/' + i, 8)
  for (const word of new Set(body.toLowerCase().match(/[\p{L}]+/gu) || [])) add(word, 1)
  return v
}
function supports(relation, value, body) {
  const term = value.trim().toLowerCase()
  if (!anchors[relation] || term.length < 2 || stop.has(term) || !/^[\p{L}]+$/u.test(term)) return false
  return new RegExp('(?<![\\p{L}])(?:'+anchors[relation]+')\\s+(?:(?:the|a|an)\\s+)?'+term+'(?![\\p{L}])','iu').test(body)
}
async function main() {
  const corpus = JSON.parse(fs.readFileSync(documents))
  const native = JSON.parse(gunzipSync(fs.readFileSync(outcomes)))
  const cases = new Map(native.map(({case:id,donor,receiver,relation}) => [id,{donor,receiver,relation}]))
  const passages = new Map()
  for (const {qid,documents:pages} of corpus) for (const [url,body] of pages) {
    const words = body.trim().split(/\s+/)
    for (let start=0; start<words.length; start+=40) {
      const text=words.slice(start,start+48).join(' ')
      const id=sha(qid+'\n'+url+'\n'+text)
      passages.set(id,{qid,url,text})
    }
  }
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'plato-evidence-'))
  try {
    const db=new VectorDb({dimensions:256,storagePath:path.join(dir,'index'),distanceMetric:'Cosine'})
    await db.insertBatch([...passages].map(([id,p])=>({id,vector:embedding(p.qid,p.text)})))
    const rows=[]
    for (const {case:id,qid,documents:pages} of corpus) {
      const {donor,receiver,relation}=cases.get(id)
      const hits=await db.search({vector:embedding(qid,anchors[relation]||''),k:20})
      const matched={donor:[],receiver:[]}
      for(const h of hits) {
        const p=passages.get(h.id)
        if(p.qid!==qid) continue
        for(const [arm,value] of Object.entries({donor,receiver})) {
          if(supports(relation,value,p.text)) matched[arm].push({url:p.url,passage:h.id})
        }
      }
      const decision=matched.receiver.length && !matched.donor.length?'receiver':matched.donor.length && !matched.receiver.length?'donor': 'abstain'
      rows.push({case:id,qid,has_page:!!pages.length,matched,decision,prediction:decision==='receiver'?receiver:donor})
    }
    fs.writeFileSync(destination,JSON.stringify({passages:passages.size,rows}))
  } finally { fs.rmSync(dir,{recursive:true,force:true}) }
}
main().catch(e=>{console.error(e);process.exitCode=1})
