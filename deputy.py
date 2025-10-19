#!/usr/bin/env python3
"""
deputy.py  —— 数据发送端
协议帧（大端）：
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|      type     |   sample_id   |      seq      |  json_len     |
|    (1001)     |    (uint16)   |   (uint16)    |   (uint16)    |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                           JSON payload                        |
|                              ...                              |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
"""
import socket
import struct
import json
import threading
from utils.loader import MatLoader   # 上一段给出的 MatLoader

# ---------------- 可配置参数 ----------------
MAT_PATH      = 'data/no_failed.mat'
TCP_BIND_IP   = '0.0.0.0'
TCP_PORT      = 9000
WIN           = 50                # 每帧 50 条时间序
TYPE_DATA     = 1001              # 2 字节
TYPE_EOF      = 1002
# ------------------------------------------

loader = MatLoader(MAT_PATH)
N_SAMPLE, N_POINT = loader.n_sample, loader.n_point

def send_sample(conn, sample_id: int):
    print(f'[Deputy] >>> 开始发送样本 {sample_id}')  # ← 新增
    """把单个样本分窗口发完"""
    for start in range(0, N_POINT, WIN):
        batch = loader.slice(sample_id, start, WIN)          # List[Dict]
        payload = json.dumps(batch).encode('utf-8')
        header = struct.pack('>HHHH', TYPE_DATA, sample_id, start, len(payload))
        conn.sendall(header + payload)
    # 样本级 EOF
    eof_head = struct.pack('>HHHH', TYPE_EOF, sample_id, 0xFFFF, 0)
    conn.sendall(eof_head)
    print(f'[Deputy] <<< 样本 {sample_id} 发送完成')  # ← 新增

def client_handler(conn, addr):
    print('[Deputy] client connected:', addr)
    try:
        for sid in range(N_SAMPLE):
            send_sample(conn, sid)
        print('[Deputy] all samples transmitted')
    except (BrokenPipeError, ConnectionResetError):
        print('[Deputy] connection lost')
    finally:
        conn.close()

def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((TCP_BIND_IP, TCP_PORT))
    sock.listen(5)
    print('[Deputy] listening on', TCP_PORT)
    while True:
        conn, addr = sock.accept()
        threading.Thread(target=client_handler, args=(conn, addr), daemon=True).start()

if __name__ == '__main__':
    main()