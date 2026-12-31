/** Minimal Node typings for the parity test (reads the shipped
 *  pack from disk). The app tsconfig intentionally has no @types/node;
 *  these declarations cover only what rateSim.test.ts uses. */
declare module 'node:fs' {
  export function readFileSync(path: URL, encoding: 'utf8'): string
}
declare module 'node:zlib' {
  export function gunzipSync(data: Uint8Array): Uint8Array & {
    buffer: ArrayBuffer; byteOffset: number; byteLength: number
  }
}
declare const Buffer: {
  from(data: string, encoding: 'base64'): Uint8Array
}
