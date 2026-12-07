namespace WTrack {
    export interface CenterData {definition:Definition;category:string;description:string;source_model_id?:string;thumbnail?:string}
    export interface CenterEntry {id:string;name:string;status:'active'|'archived';version:number;project_id?:string;data:CenterData}

    export const centerCategories = { ...WTrack.families, custom: '编码设计', collection: '自定义分类' };
    export function centerDefaults():CenterEntry[] {
        return WTrack.CATALOG.map(m => ({ id: 'catalog-' + WCode.sha256(m.id).slice(0, 24), name: m.name, status: 'active', version: 1,
            data: { definition: { kind: 'catalog', model_id: m.id, model_sha256: m.sha256 }, category: m.family,
                description: '', thumbnail: m.thumbnail, source_model_id: m.id } }));
    }
    export function validateCenterData(d:CenterData):CenterData {
        if (!d || typeof d.category !== 'string' || !d.category.trim() || d.category.length > 60 || typeof d.description !== 'string' || d.description.length > 2000)
            throw Error('INVALID_CENTER_ENTRY · 分类或描述无效');
        const s = WTrack.blank();
        s.definitions.entry = d.definition;
        WTrack.validate(s);
        if (d.definition.kind === 'code' && WSource.decode(d.definition.geometry_code!).pairs.length > 8)
            throw Error('GEOMETRY_BUDGET · 参数化几何最多 8 条轨道');
        if (d.source_model_id)
            WTrack.model(d.source_model_id);
        const data:CenterData = { definition: JSON.parse(JSON.stringify(d.definition)), category: d.category, description: d.description };
        if (d.source_model_id)
            data.source_model_id = d.source_model_id;
        if (d.definition.kind === 'catalog')
            data.thumbnail = WTrack.model(d.definition.model_id!).thumbnail;
        return data;
    }
    export function centerGeometryKey(d:Definition):string { return d.kind === 'catalog' ? 'catalog:' + d.model_id : d.geometry_code!; }
}