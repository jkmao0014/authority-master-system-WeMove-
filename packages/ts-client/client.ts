/** Small hand-written transport. OpenAPI snapshot is in packages/contracts.
 * This is not a claim of full generated domain types; regenerate for the next release.
 */
export type ApiError = {code:string; message:string; details:unknown; trace_id:string};
export class WemoveClient {
  constructor(private readonly baseUrl='', private readonly token='') {}
  async request<T>(path:string, method='GET', body?:unknown):Promise<T> {
    const response=await fetch(this.baseUrl+'/api/v1'+path,{method,
      headers:{'Content-Type':'application/json',...(this.token?{Authorization:'Bearer '+this.token}:{})},
      body:body===undefined?undefined:JSON.stringify(body)});
    const payload=await response.json() as {data:T;error?:ApiError};
    if(!response.ok||payload.error)throw new Error(payload.error?.code+': '+payload.error?.message);
    return payload.data;
  }
}
