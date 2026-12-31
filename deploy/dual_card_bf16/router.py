#!/usr/bin/env python3
"""Zero-overhead async streaming HTTP reverse proxy with Least-Inflight routing.

Routes requests across 2 lock-free NUMA-0 Ascend 910B4 workers (:8001, :8002)
with zero cross-card PCIe HCCL communication and zero DP sync barriers.
"""
import asyncio
import sys

BACKENDS = [("127.0.0.1", 8001), ("127.0.0.1", 8002)]
INFLIGHT = [0, 0]
RR = 0


def pick_backend() -> int:
    global RR
    # Least-inflight with round-robin tie-breaking
    if INFLIGHT[0] < INFLIGHT[1]:
        return 0
    if INFLIGHT[1] < INFLIGHT[0]:
        return 1
    idx = RR % 2
    RR += 1
    return idx


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    try:
        while True:
            chunk = await reader.read(65536)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle_client(c_reader: asyncio.StreamReader, c_writer: asyncio.StreamWriter):
    idx = pick_backend()
    INFLIGHT[idx] += 1
    b_writer = None
    try:
        host, port = BACKENDS[idx]
        b_reader, b_writer = await asyncio.open_connection(host, port)
        t1 = asyncio.create_task(pipe(c_reader, b_writer))
        t2 = asyncio.create_task(pipe(b_reader, c_writer))
        done, pending = await asyncio.wait([t1, t2], return_when=asyncio.FIRST_COMPLETED)
        if t2 in pending:
            await t2
        for p in pending:
            p.cancel()
    except Exception:
        try:
            c_writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            await c_writer.drain()
        except Exception:
            pass
    finally:
        INFLIGHT[idx] -= 1
        for w in (b_writer, c_writer):
            if w is not None:
                try:
                    w.close()
                except Exception:
                    pass


async def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = await asyncio.start_server(handle_client, "0.0.0.0", port, backlog=512)
    print(f"[ROUTER] Lock-free Least-Inflight proxy listening on 0.0.0.0:{port} -> {BACKENDS}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
