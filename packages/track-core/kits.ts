namespace WTrack {
    export interface KitItem { definition:Definition; name:string; quantity:number; entry_id?:string; thumbnail?:string }
    export interface KitData { schema_version:'block-kit@1'; capacity:number; description:string; items:KitItem[] }
    export interface KitRecord { id:string; name:string; version:number; status:'active'|'archived'; data:KitData }
    export interface KitSnapshot { id:string; name:string; version:number; data:KitData; sha256:string }
    export interface StockRow extends KitItem { key:string; used:number; remaining:number }
    export interface StockReport { capacity:number; used:number; remaining:number; rows:StockRow[]; issues:string[] }

    export const definitionKey = (d:Definition):string => WCode.sha256(WCode.canonical(d));
    export function validateKit(data:KitData):KitData {
        if (!data || data.schema_version !== 'block-kit@1' || !Number.isInteger(data.capacity) || data.capacity < 1 || data.capacity > 1000)
            throw Error('INVALID_KIT · 套装容量应为 1–1000 的整数');
        if (typeof data.description !== 'string' || data.description.length > 2000 || !Array.isArray(data.items) || data.items.length > 200)
            throw Error('INVALID_KIT · 套装描述或明细无效');
        const seen = new Set<string>();
        const items = data.items.map(item => {
            if (!item || !Number.isInteger(item.quantity) || item.quantity < 1 || item.quantity > 1000 || typeof item.name !== 'string' || !item.name.trim() || item.name.length > 120)
                throw Error('INVALID_KIT_ITEM · 每种积木必须有名称和正整数数量');
            const definition = validateCenterData({ definition:item.definition, category:'collection', description:'' }).definition;
            const key = definitionKey(definition);
            if (seen.has(key)) throw Error('DUPLICATE_KIT_ITEM · 相同积木应合并数量');
            seen.add(key);
            const row:KitItem = { definition, name:item.name.trim(), quantity:item.quantity };
            if (typeof item.entry_id === 'string') row.entry_id = item.entry_id;
            if (definition.kind === 'catalog') row.thumbnail = model(definition.model_id!).thumbnail;
            return row;
        });
        if (items.reduce((n, r) => n + r.quantity, 0) > data.capacity)
            throw Error('KIT_CAPACITY_EXCEEDED · 明细数量超过套装总数');
        return { schema_version:'block-kit@1', capacity:data.capacity, description:data.description, items };
    }
    export const kitTotal = (data:KitData):number => data.items.reduce((n, r) => n + r.quantity, 0);
    export function freezeKit(record:KitRecord):KitSnapshot {
        if (record.status !== 'active') throw Error('KIT_ARCHIVED · 套装已归档');
        const data = validateKit(record.data);
        if (kitTotal(data) !== data.capacity) throw Error('KIT_INCOMPLETE · 请先配齐套装，当前 ' + kitTotal(data) + ' / ' + data.capacity + ' 块');
        const body = { id:record.id, name:record.name, version:record.version, data };
        return { ...body, sha256:WCode.sha256(WCode.canonical(body)) };
    }
    export function validateKitSnapshot(snapshot:KitSnapshot):KitSnapshot {
        if (!snapshot || typeof snapshot.id !== 'string' || !snapshot.id || typeof snapshot.name !== 'string' || !snapshot.name.trim() || !Number.isInteger(snapshot.version) || snapshot.version < 1)
            throw Error('INVALID_KIT_SNAPSHOT · 套装版本信息无效');
        const frozen = freezeKit({ ...snapshot, status:'active' });
        if (snapshot.sha256 !== frozen.sha256) throw Error('KIT_HASH_MISMATCH · 套装明细与冻结摘要不符');
        return frozen;
    }
    /** Inventory is derived from placed definitions, including hidden and locked instances. */
    export function inventory(s:Scheme):StockReport|null {
        if (!s.kit) return null;
        const snapshot = validateKitSnapshot(s.kit), issues:string[] = [];
        const rows:StockRow[] = snapshot.data.items.map(row => ({ ...row, key:definitionKey(row.definition), used:0, remaining:row.quantity }));
        const map = new Map(rows.map(row => [row.key, row]));
        for (const item of s.instances) {
            const d = s.definitions[item.definition_ref];
            if (!d) { issues.push(item.id + '：缺少定义'); continue; }
            const row = map.get(definitionKey(d));
            if (!row) issues.push(item.id + '：不属于当前套装');
            else { row.used++; row.remaining--; }
        }
        for (const row of rows) if (row.remaining < 0) issues.push(row.name + '：需要 ' + row.used + ' 块，套装仅有 ' + row.quantity + ' 块');
        if (s.instances.length > snapshot.data.capacity) issues.push('搭建数量超过套装总数');
        return { capacity:snapshot.data.capacity, used:s.instances.length, remaining:snapshot.data.capacity - s.instances.length, rows, issues };
    }
    export function assertStock(s:Scheme, d?:Definition):void {
        const stock = inventory(s);
        if (!stock) return;
        if (stock.issues.length) throw Error('INVENTORY_EXCEEDED · ' + stock.issues.join('；'));
        if (d) {
            const row = stock.rows.find(row => row.key === definitionKey(d));
            if (!row) throw Error('OUTSIDE_KIT · 当前套装不提供此积木');
            if (row.remaining < 1) throw Error('OUT_OF_STOCK · ' + row.name + ' 已用完，删除一块后可再次使用');
        }
    }
    export function kitDefaults():KitRecord[] {
        const templates:KitRecord[] = Array.from({ length:13 }, (_, i) => ({ id:'standard-kit-' + String(i + 1).padStart(2,'0'),
            name:'标准类型 ' + String(i + 1).padStart(2,'0'), version:1, status:'active',
            data:{ schema_version:'block-kit@1', capacity:16, description:'16 块标准套装，按实际装箱清单配置积木及数量。', items:[] } }));
        const quantities:[string,number][] = [['base/base',4],['edited/2',6],['edited/31',1],['edited/5',5]];
        const items = quantities.map(([id,quantity]) => { const m = model(id); return { definition:{kind:'catalog' as const,model_id:id,model_sha256:m.sha256}, name:m.name, quantity, thumbnail:m.thumbnail }; });
        return [{ id:'kit-learning-16',name:'直轨与转弯 · 16块组合示例',version:1,status:'active',
            data:{schema_version:'block-kit@1',capacity:16,description:'支撑 4 块、直轨 6 块、十字轨 1 块、转弯轨 5 块。',items} }, ...templates];
    }
    export function directionLabel(normal:V):string {
        const axis = [0,1,2].sort((a,b) => Math.abs(normal[b]) - Math.abs(normal[a]))[0];
        return axis === 2 ? (normal[2] > 0 ? '顶部开口' : '底部开口') : (normal[axis] > 0 ? '+' : '−') + 'XY'[axis] + ' 侧面开口';
    }
}
