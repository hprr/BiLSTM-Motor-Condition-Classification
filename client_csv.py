#!/usr/bin/env python3
"""
client_csv.py  —— 接收并实时写入 CSV
"""
import socket
import struct
import json
import csv
import os

SERVER_IP = '127.0.0.1'
SERVER_PORT = 9000
HEADER_LEN  = 8          # 2+2+2+2
CSV_FILE    = 'recv.csv'

def recv_exact(sock, n):
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionResetError
        buf += chunk
    return buf

def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((SERVER_IP, SERVER_PORT))
    print('[Client] connected -> appending to', CSV_FILE)
    need_header = not os.path.exists(CSV_FILE)
    try:
        with open(CSV_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            if need_header:
                writer.writerow(['sample_id', 't', 'Ua', 'Ub', 'Uc',
                                 'Ia', 'Ib', 'Ic', 'Ir', 'Spd'])
            while True:
                header = recv_exact(sock, HEADER_LEN)
                typ, sid, seq, js_len = struct.unpack('>HHHH', header)
                if js_len == 0:  # ← 新增
                    print(f'[Client] EOF frame  sample_id={sid}')
                    continue
                payload = recv_exact(sock, js_len)
                batch = json.loads(payload.decode('utf-8'))
                for obj in batch:
                    writer.writerow([sid, obj['t'],
                                     *obj['V'], *obj['I'],
                                     obj['Ir'], obj['Spd']])
                print(f'[Client] wrote frame  type={typ}  sample_id={sid}  seq={seq}  rows={len(batch)}')
                if typ == 1002:
                    print(f'[Client] sample {sid} finished')
    except (ConnectionResetError, BrokenPipeError):
        print('[Client] server closed connection')
    except KeyboardInterrupt:
        print('[Client] interrupted by user')
    finally:
        sock.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('[Client] bye')