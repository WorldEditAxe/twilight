import re,sys
name=sys.argv[1]; pat=re.compile(sys.argv[2])
cur=None
for line in open(f'/home/agent/vkcts-results/{name}/TestResults.qpa', errors='replace'):
    if line.startswith('#beginTestCaseResult '): cur=line.split()[1]; buf=[]
    elif cur and line.startswith('#endTestCaseResult'):
        t=''.join(buf)
        m=re.search(r'<Result StatusCode="(\w+)">', t)
        if m and m.group(1)=='Fail' and pat.search(cur): print(cur)
        cur=None
    elif cur: buf.append(line)
