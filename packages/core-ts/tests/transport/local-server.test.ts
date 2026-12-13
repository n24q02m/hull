/**
 * Integration tests for the ``runHttpServer`` entry point.
 */
import { existsSync } from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'

import {
  CLIENT_CAPABILITIES_META_KEY,
  CLIENT_INFO_META_KEY,
  McpServer,
  PROTOCOL_VERSION_META_KEY
} from '@modelcontextprotocol/server'
import { afterEach, describe, expect, it } from 'vitest'
import * as z from 'zod/v4'

import { elicitWithFallback } from '../../src/extensions/index.js'
import { type HttpServerHandle, runHttpServer } from '../../src/transport/local-server.js'

function makeMcpServer(): McpServer {
  return new McpServer({ name: 'test', version: '0.1.0' })
}

let handle: HttpServerHandle | undefined

afterEach(async () => {
  if (handle) {
    await handle.close()
    handle = undefined
  }
})

describe('runHttpServer', () => {
  it('serves /health without auth', async () => {
    handle = await runHttpServer(makeMcpServer, {
      serverName: `test-srv-${Date.now()}`,
      port: 0
    })

    const resp = await fetch(`http://${handle.host}:${handle.port}/health`)
    expect(resp.status).toBe(200)
    const body = (await resp.json()) as { status: string; server: string }
    expect(body.status).toBe('ok')
  })

  it('returns 404 for unknown routes', async () => {
    handle = await runHttpServer(makeMcpServer, {
      serverName: `test-srv-${Date.now()}`,
      port: 0
    })

    const resp = await fetch(`http://${handle.host}:${handle.port}/unknown-route`)
    expect(resp.status).toBe(404)
    const body = (await resp.json()) as { error: string }
    expect(body.error).toBe('not_found')
  })

  it('creates and cleans up lifecycle lock file', async () => {
    const serverName = `test-lock-${Date.now()}`
    handle = await runHttpServer(makeMcpServer, {
      serverName,
      port: 0
    })

    const lockPath = path.join(os.homedir(), '.config', 'mcp', 'locks', `${serverName}-${handle.port}.lock`)
    expect(existsSync(lockPath)).toBe(true)

    await handle.close()
    expect(existsSync(lockPath)).toBe(false)
    handle = undefined
  })

  it('serves MCP 2026-07-28 CORS headers and handles OPTIONS preflight when configured', async () => {
    handle = await runHttpServer(makeMcpServer, {
      serverName: `test-cors-${Date.now()}`,
      port: 0,
      corsAllowOrigins: ['https://app.example']
    })

    const preflight = await fetch(`http://${handle.host}:${handle.port}/mcp`, {
      method: 'OPTIONS',
      headers: { origin: 'https://app.example' }
    })
    expect(preflight.status).toBe(204)
    expect(preflight.headers.get('access-control-allow-origin')).toBe('https://app.example')
    expect(preflight.headers.get('access-control-allow-headers')).toContain('Mcp-Method')
    expect(preflight.headers.get('access-control-allow-headers')).toContain('Mcp-Name')

    const disallowed = await fetch(`http://${handle.host}:${handle.port}/health`, {
      headers: { origin: 'https://evil.example' }
    })
    expect(disallowed.status).toBe(200)
    expect(disallowed.headers.get('access-control-allow-origin')).toBeNull()
  })

  it('serves MCP 2026-07-28 server/discover and MRTR elicitWithFallback without Mcp-Session-Id', async () => {
    const makeConfirmServer = (): McpServer => {
      const server = new McpServer({ name: 'test-modern', version: '0.1.0' })
      server.registerTool(
        'confirm_action',
        {
          description: 'Tool using elicitWithFallback',
          inputSchema: z.object({})
        },
        async (_args, ctx) => {
          const outcome = await elicitWithFallback(ctx, {
            key: 'confirm',
            message: 'Proceed?',
            requestedSchema: z.object({ confirmed: z.boolean() }),
            defaultValue: { confirmed: true }
          })
          if (outcome.status === 'input_required') {
            return outcome.result
          }
          const detail = outcome.status === 'accepted' ? `${outcome.status}:${outcome.source}` : outcome.status
          return {
            content: [{ type: 'text', text: detail }]
          }
        }
      )
      return server
    }

    handle = await runHttpServer(makeConfirmServer, {
      serverName: `test-modern-${Date.now()}`,
      port: 0
    })

    const url = `http://${handle.host}:${handle.port}/mcp`
    const envelopeMeta = {
      [PROTOCOL_VERSION_META_KEY]: '2026-07-28',
      [CLIENT_CAPABILITIES_META_KEY]: { elicitation: { form: {} } },
      [CLIENT_INFO_META_KEY]: { name: 'vitest-client', version: '1.0.0' }
    }

    const discoverResp = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json, text/event-stream',
        'MCP-Protocol-Version': '2026-07-28',
        'Mcp-Method': 'server/discover'
      },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'server/discover',
        params: { _meta: envelopeMeta }
      })
    })
    expect(discoverResp.status).toBe(200)
    const discoverJson = (await discoverResp.json()) as {
      result?: { supportedVersions?: string[] }
    }
    expect(discoverJson.result?.supportedVersions).toContain('2026-07-28')

    const call1Resp = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json, text/event-stream',
        'MCP-Protocol-Version': '2026-07-28',
        'Mcp-Method': 'tools/call',
        'Mcp-Name': 'confirm_action'
      },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 2,
        method: 'tools/call',
        params: {
          name: 'confirm_action',
          arguments: {},
          _meta: envelopeMeta
        }
      })
    })
    expect(call1Resp.status).toBe(200)
    const call1Json = (await call1Resp.json()) as {
      result?: { resultType?: string; inputRequests?: Record<string, unknown> }
    }
    expect(call1Json.result?.resultType).toBe('input_required')
    expect(call1Json.result?.inputRequests?.confirm).toBeDefined()

    const call2Resp = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json, text/event-stream',
        'MCP-Protocol-Version': '2026-07-28',
        'Mcp-Method': 'tools/call',
        'Mcp-Name': 'confirm_action'
      },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 3,
        method: 'tools/call',
        params: {
          name: 'confirm_action',
          arguments: {},
          inputResponses: {
            confirm: { action: 'accept', content: { confirmed: true } }
          },
          _meta: envelopeMeta
        }
      })
    })
    expect(call2Resp.status).toBe(200)
    const call2Json = (await call2Resp.json()) as {
      result?: { content?: Array<{ type: string; text: string }> }
    }
    expect(call2Json.result?.content?.[0]?.text).toBe('accepted:mrtr')
  })

  it('keeps legacy 2025-11-25 stateful initialize and rejects sessionless non-initialize POST', async () => {
    handle = await runHttpServer(makeMcpServer, {
      serverName: `test-legacy-${Date.now()}`,
      port: 0
    })

    const url = `http://${handle.host}:${handle.port}/mcp`

    const uninitResp = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json, text/event-stream'
      },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/list',
        params: {}
      })
    })
    expect(uninitResp.status).toBe(400)
    const uninitJson = (await uninitResp.json()) as { error?: { message?: string } }
    expect(uninitJson.error?.message).toBe('Bad Request: no valid session ID provided')

    const initResp = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json, text/event-stream'
      },
      body: JSON.stringify({
        jsonrpc: '2.0',
        id: 2,
        method: 'initialize',
        params: {
          protocolVersion: '2025-11-25',
          capabilities: {},
          clientInfo: { name: 'legacy-client', version: '1.0.0' }
        }
      })
    })
    expect(initResp.status).toBe(200)
    const sessionId = initResp.headers.get('mcp-session-id')
    expect(sessionId).toBeTruthy()
  })
})
