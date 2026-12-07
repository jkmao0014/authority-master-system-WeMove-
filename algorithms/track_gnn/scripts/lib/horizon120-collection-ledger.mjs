import { existsSync,mkdirSync,readFileSync,readdirSync,openSync,writeFileSync,fsyncSync,closeSync,renameSync } from 'node:fs';
import { resolve } from 'node:path';
import { randomBytes,randomUUID,createCipheriv,createHmac,timingSafeEqual } from 'node:crypto';
import { read,json,digest,immutable } from './physical-pilot-files.mjs';

const need=(ok,why)=>{if(!ok)throw Error('P54B-ledger-'+why);};
export function sealRecord(record,key,aad){
    need(Buffer.isBuffer(key)&&key.length===32,'key');const iv=randomBytes(12),cipher=createCipheriv('aes-256-gcm',key,iv);
    cipher.setAAD(Buffer.from(json(aad)));const ciphertext=Buffer.concat([cipher.update(Buffer.from(json(record))),cipher.final()]),
        body={algorithm:'AES-256-GCM',aad,iv:iv.toString('hex'),tag:cipher.getAuthTag().toString('hex'),ciphertext:ciphertext.toString('base64')};
    return{...body,signature:createHmac('sha256',key).update('P54B-sealed-envelope\0'+json(body)).digest('hex')};
}
// Authentication only: this collector intentionally has no decrypt/open API.
export function validateSeal(sealed,key,aad){
    const{signature,...body}=sealed;need(Object.keys(sealed).sort().join(',')==='aad,algorithm,ciphertext,iv,signature,tag','sealed-fields');
    need(body.algorithm==='AES-256-GCM'&&json(body.aad)===json(aad)&&/^[a-f0-9]{24}$/.test(body.iv)&&/^[a-f0-9]{32}$/.test(body.tag)
        &&typeof body.ciphertext==='string'&&body.ciphertext.length>0&&Buffer.from(body.ciphertext,'base64').toString('base64')===body.ciphertext
        &&/^[a-f0-9]{64}$/.test(signature),'sealed-format');
    const expected=createHmac('sha256',key).update('P54B-sealed-envelope\0'+json(body)).digest();
    need(timingSafeEqual(expected,Buffer.from(signature,'hex')),'sealed-authentication');return true;
}
export function keyFile(file,readOnly=false){
    if(!existsSync(file)){need(!readOnly,'missing-sealed-key-no-regeneration');mkdirSync(resolve(file,'..'),{recursive:true});
        const fd=openSync(file,'wx',0o600);try{writeFileSync(fd,randomBytes(32));fsyncSync(fd);}finally{closeSync(fd);}}
    const key=readFileSync(file);need(key.length===32,'key-size');return key;
}
export class CollectionLedger{
    constructor({directory,contextHash,rows,validateRecord,keyPath,readOnly=false}){
        need(/^[a-f0-9]{64}$/.test(contextHash)&&rows.length===132&&new Set(rows.map(r=>r.candidateId)).size===132
            &&typeof validateRecord==='function'&&typeof readOnly==='boolean','options');
        this.directory=directory;this.contextHash=contextHash;this.rows=rows;this.validateRecord=validateRecord;this.keyPath=keyPath;this.readOnly=readOnly;
        this.cache=new Map();if(!readOnly)for(const part of['','claims','results'])mkdirSync(resolve(directory,part),{recursive:true});
    }
    row(id){const row=this.rows.find(r=>r.candidateId===id);need(row,'unknown-candidate');return row;}
    file(part,id){this.row(id);return resolve(this.directory,part,id+'.json');}
    claim(id){need(!this.readOnly,'read-only');this.row(id);if(existsSync(this.file('results',id))){this.result(id);return null;}
        need(!existsSync(this.file('claims',id)),'unresolved-claim-no-auto-rerun');
        const claim={candidateId:id,physicalContextHash:this.contextHash,nonce:randomUUID()};immutable(this.file('claims',id),json(claim));return claim;
    }
    commit(id,record,claim){
        need(!this.readOnly,'read-only');const row=this.row(id);need(json(claim)===json(read(this.file('claims',id))),'claim-mismatch');
        this.validateRecord(record,row);const recordSHA256=digest(json(record));
        if(existsSync(this.file('results',id))){const existing=this.result(id);need(existing.recordSHA256===recordSHA256,'overwrite-refused');return existing;}
        const aad={candidateId:id,physicalContextHash:this.contextHash,reservedRole:row.reservedRole,runStatus:record.runStatus,recordSHA256},
            body={...aad,claimNonce:claim.nonce,storage:row.reservedRole==='test-sealed-new'?'encrypted-test-label':'development-record',
                ...(row.reservedRole==='test-sealed-new'?{sealed:sealRecord(record,keyFile(this.keyPath),aad)}:{record})},
            envelope={...body,envelopeSHA256:digest(json(body))};
        immutable(this.file('results',id),json(envelope));return this.result(id);
    }
    result(id){
        const row=this.row(id),bytes=readFileSync(this.file('results',id)),hash=digest(bytes);
        if(this.cache.get(id)?.hash===hash)return this.cache.get(id).envelope;
        const envelope=JSON.parse(bytes),{envelopeSHA256,...body}=envelope,claim=read(this.file('claims',id));
        need(digest(json(body))===envelopeSHA256&&envelope.candidateId===id&&envelope.physicalContextHash===this.contextHash
            &&envelope.reservedRole===row.reservedRole&&envelope.claimNonce===claim.nonce&&claim.candidateId===id&&claim.physicalContextHash===this.contextHash
            &&['completed','execution-error'].includes(envelope.runStatus)&&/^[a-f0-9]{64}$/.test(envelope.recordSHA256),'envelope-context');
        const aad={candidateId:id,physicalContextHash:this.contextHash,reservedRole:row.reservedRole,runStatus:envelope.runStatus,recordSHA256:envelope.recordSHA256};
        if(row.reservedRole==='test-sealed-new'){
            need(envelope.storage==='encrypted-test-label'&&!('record'in envelope)&&Object.keys(envelope).length===9,'test-plaintext-leak');
            validateSeal(envelope.sealed,keyFile(this.keyPath,true),aad);
        }else{
            need(envelope.storage==='development-record'&&!('sealed'in envelope)&&digest(json(envelope.record))===envelope.recordSHA256,'development-record-hash');
            this.validateRecord(envelope.record,row);
        }
        this.cache.set(id,{hash,envelope});return envelope;
    }
    recover(){
        for(const part of['claims','results'])for(const f of readdirSync(resolve(this.directory,part))){
            const id=f.slice(0,-5);need(f===id+'.json','unexpected-file');this.row(id);
            if(part==='results')this.result(id);else{const c=read(this.file(part,id));need(c.candidateId===id&&c.physicalContextHash===this.contextHash&&typeof c.nonce==='string','claim-context');}
        }
        const rows=this.rows.map(r=>{
            if(existsSync(this.file('results',r.candidateId))){const e=this.result(r.candidateId);return{...r,runStatus:e.runStatus,recordSHA256:e.recordSHA256,
                envelopeSHA256:digest(readFileSync(this.file('results',r.candidateId))),sealed:e.storage==='encrypted-test-label'};}
            return{...r,runStatus:existsSync(this.file('claims',r.candidateId))?'interrupted-unresolved':'not-run',recordSHA256:null,envelopeSHA256:null,sealed:r.reservedRole==='test-sealed-new'};
        });return{rows,counts:rows.reduce((a,r)=>(a[r.runStatus]=(a[r.runStatus]??0)+1,a),{})};
    }
}
export function updatePointer(file,value,readOnly=false){
    const content=json(value);if(existsSync(file)&&readFileSync(file,'utf8')===content)return;
    need(!readOnly,'checkpoint-rebuild-needed');const next=file+'.'+randomUUID()+'.next';immutable(next,content);renameSync(next,file);
}
