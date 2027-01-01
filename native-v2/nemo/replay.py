"""Replay the matched text-only cases against an idle Wizza API, one request at a time."""
import argparse
import ast
import json
import re
import time
import urllib.request as http

CASES = {
    "a": "Answer with just the integer. What is 357 multiplied by 26?",
    "b": "Reply only with the final integer. You have 120 units, sell 37, receive 18, then lose 9. Units remaining?",
    "c": "Extract the region field only as a single word. Input: {\"id\":88,\"region\":\"Osaka\",\"type\":\"city\"}. Do not write an explanation.",
    "d": "Return this message as JSON and nothing else. Use two keys, id as a number and valid as a boolean. Record 61 is valid.",
    "e": "What is the output of Python print(sum(i*i for i in range(1,6)))? Return only the integer.",
    "f": "Only output the exact string after FINAL. START = RX391. MIDDLE = GH212. FINAL = JK714.",
    "g": "A queue starts empty. Push A, push B, pop the front, push C, pop the front. Give the only item left as one capital letter.",
    "h": "Return the next number alone: 3, 7, 15, 31, 63, ? The rule is twice the previous value plus one.",
    "sort": "Sort these numbers from smallest to largest. Return only a JSON array of integers: 13, -74, 8, 19, 42, -7, 0, 19, 11.",
    "thai": "ตอบเพียงชื่อจังหวัดในภาษาไทย จังหวัดใดมีอำเภอแม่ริม",
    "ids": "Return a JSON array of all the integers from 1 to 60 inclusive. Return only the array.",
    "code": "Write only Python code. Write a function called squares(n) returning the list of squares of all even integers from 0 through n inclusive. Include three assert statements to test the function."
}


def grade(task, answer):
    text = answer.strip().replace('**','')
    try:
        if task == 'd':
            data = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', text))
            return data == dict(id=61, valid=True) and data['valid'] is True
        if task == 'ids':
            return json.loads(answer) == list(range(1, 61))
        if task == 'code':
            return code_ok(answer)
        return text == {'a':'9282','b':'92','c':'Osaka','e':'55','f':'JK714','g':'C','h':'127',
                        'sort':'[-74, -7, 0, 8, 11, 13, 19, 19, 42]', 'thai':'เชียงใหม่'}[task]
    except (TypeError, AttributeError, ValueError, SyntaxError, KeyError):
        return False


def code_ok(s):
    body=ast.parse(s.strip().removeprefix('\x60\x60\x60python').removesuffix('\x60\x60\x60').strip()).body
    if len(body)!=4 or not isinstance(body[0],ast.FunctionDef) or body[0].name!='squares':return False
    f=body[0]
    if len(f.body)!=1 or not isinstance(f.body[0],ast.Return) or ast.unparse(f.args)!='n':return False
    expr=ast.unparse(f.body[0].value)
    if expr not in ('[i ** 2 for i in range(0, n + 1, 2)]','[i * i for i in range(n + 1) if i % 2 == 0]','[i * i for i in range(0, n + 1, 2)]','[i ** 2 for i in range(n + 1) if i % 2 == 0]'):return False
    for a in body[1:]:
        if not isinstance(a,ast.Assert):return False
        c=a.test
        if len(c.ops)!=1 or not isinstance(c.ops[0],ast.Eq) or c.left.func.id!='squares' or len(c.left.args)!=1:return False
        n=ast.literal_eval(c.left.args[0])
        if type(n)!=int or not 0<=n<=500 or ast.literal_eval(c.comparators[0])!=[i*i for i in range(0,n+1,2)]:return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=argparse.FileType('x', encoding='utf-8'))
    parser.add_argument('--port', type=int, default=8090)
    opts = parser.parse_args()
    base = 'http://127.0.0.1:'+str(opts.port)
    def request(path, body=None):
        data = json.dumps(body).encode() if body else None
        req = http.Request(base+path, data, {'Content-Type':'application/json'})
        with http.urlopen(req, timeout=1800) as response:
            return json.load(response)
    model = request('/v1/models')['data'][0]['id']
    results = []
    for key, prompt in CASES.items():
        start = time.perf_counter()
        reply = request('/v1/chat/completions', dict(model=model, temperature=0, top_k=1, seed=42,
                        max_tokens=131072, enable_thinking=True, reasoning_effort='low',
                        messages=[dict(role='user', content=prompt)]))
        seconds = time.perf_counter()-start
        choice = reply['choices'][0]
        answer = choice['message']['content'].strip()
        rec = request('/api/wizza/telemetry')['model_state']['requests'][0]
        results.append(dict(task=key, answer=answer, correct=grade(key,answer), seconds=seconds,
                            finish=choice['finish_reason'], prompt=rec['prompt_total'],
                            tokens=rec['output_tokens'], decode=rec['decode_tok_s'],
                            first=rec['first_engine_token_s']))
    speed = sum(x['tokens'] for x in results)/sum(x['tokens']/x['decode'] for x in results)
    summary = dict(model=model, correct=sum(x['correct'] for x in results), pooled_decode=speed,
                   seconds=sum(x['seconds'] for x in results))
    print(summary)
    json.dump(dict(summary=summary, results=results), opts.out, indent=2, ensure_ascii=False)


if __name__=='__main__':
    main()

