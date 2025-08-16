import requests


url = "http://127.0.0.1:9756/add_puzzle"
payload = {"fen": "r1q1r2r/2pn3p/p2p2p1/1p1Qn1B1/4P3/2P4P/P1P2P2/R5RK w - - 0 1"}

resp = requests.post(url, json=payload)
print(resp.status_code)