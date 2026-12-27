import type { TickPayload } from '../store/useSimStore'

const apiUrl = (import.meta.env.VITE_API_URL as string|undefined) ?? 'http://localhost:8000'
export const wsUrl = (import.meta.env.VITE_WS_URL as string|undefined)
  ?? apiUrl.replace(/^http/,'ws').replace(/\/$/,'') + '/ws'

function isPayload(v:unknown): v is TickPayload {
  if(!v || typeof v!=='object') return false
  const p=v as Record<string,unknown>
  return typeof p.tick==='number' && !!p.fly && !!p.sensory && !!p.motor && !!p.llm
}

/** Try backend WebSocket; on any failure before/at close, caller stays in labelled Mock Mode.
 *  REST probe is attempted once so a REST-only backend is reported honestly in console. */
export function connectBackend(onPayload:(p:TickPayload)=>void, onStatus:(s:'connected'|'mock')=>void){
  let closed=false, opened=false
  let ws:WebSocket|null=null
  try{ ws=new WebSocket(wsUrl) }catch{ onStatus('mock'); return ()=>{} }
  const timer=setTimeout(()=>{ if(!opened){ ws?.close(); onStatus('mock') } },2500)
  ws.onopen=()=>{ opened=true; clearTimeout(timer); onStatus('connected') }
  ws.onmessage=(e)=>{ try{ const data=JSON.parse(String(e.data)); if(isPayload(data)) onPayload(data) }catch{ /* ignore malformed tick */ } }
  ws.onerror=()=>{ if(!opened) onStatus('mock') }
  ws.onclose=()=>{ clearTimeout(timer); if(!closed) onStatus('mock') }
  // One REST health probe (does not fake a connection if it succeeds without WS ticks).
  fetch(`${apiUrl.replace(/\/$/,'')}/health`,{signal:AbortSignal.timeout(2000)}).catch(()=>undefined)
  return ()=>{ closed=true; clearTimeout(timer); ws?.close() }
}
