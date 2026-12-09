"""String and unreadable-detection metrics with explicit denominators."""
import re,unicodedata

def normalize(text):
 # Keep leading zeros. Letters and punctuation are not silently corrected by evaluator.
 return re.sub(r'\s+','',unicodedata.normalize('NFKC',str(text)))

def align(reference,prediction):
 a,b=normalize(reference),normalize(prediction);n,m=len(a),len(b)
 dp=[list(range(m+1))]+[[i]+[0]*m for i in range(1,n+1)]
 for i in range(1,n+1):
  for j in range(1,m+1):dp[i][j]=min(dp[i-1][j]+1,dp[i][j-1]+1,dp[i-1][j-1]+(a[i-1]!=b[j-1]))
 i,j=n,m;correct=subs=deletions=insertions=0
 while i or j:
  if i and j and dp[i][j]==dp[i-1][j-1]+(a[i-1]!=b[j-1]):
   correct+=int(a[i-1]==b[j-1]);subs+=int(a[i-1]!=b[j-1]);i-=1;j-=1
  elif i and dp[i][j]==dp[i-1][j]+1:deletions+=1;i-=1
  else:insertions+=1;j-=1
 return {'distance':dp[n][m],'correct':correct,'substitutions':subs,'deletions':deletions,'insertions':insertions,'reference_length':n}

def summarize(records,predictions):
 if len({r['id'] for r in records})!=len(records):raise ValueError('Duplicate reference IDs')
 by={r['id']:r for r in predictions}
 if len(by)!=len(predictions) or set(by)!={r['id'] for r in records}:raise ValueError('Prediction IDs must equal fixed evaluation IDs exactly')
 exact=correct=distance=chars=readable=accepted=accepted_correct=tp=fp=fn=tn=0;per=[]
 for r in records:
  p=by[r['id']]
  if type(p.get('unreadable')) is not bool:raise ValueError('unreadable must be a Boolean decision')
  reject=p['unreadable'];accepted+=int(not reject)
  text=normalize(p.get('text',''))
  detail={'id':r['id'],'reference':r.get('reading'),'prediction':text,'unreadable_gt':not r['readable'],'unreadable_pred':reject}
  if r['readable']:
   reference=normalize(r['reading'])
   if not reference or not reference.isascii() or not reference.isdigit():raise ValueError('Readable reference must be a nonempty ASCII digit string')
   a=align(reference,'' if reject else text);good=(not reject and text==reference)
   readable+=1;exact+=int(good);accepted_correct+=int(good);chars+=len(reference);correct+=a['correct'];distance+=a['distance'];detail.update(a,exact_match=good)
  else:detail.update(distance=None,exact_match=None)
  tp+=int(not r['readable'] and reject);fp+=int(r['readable'] and reject);fn+=int(not r['readable'] and not reject);tn+=int(r['readable'] and not reject)
  per.append(detail)
 positives=tp+fn
 return ({'n':len(records),'n_readable':readable,'n_unreadable':positives,'digit_accuracy':correct/chars if chars else None,
   'reading_accuracy':exact/readable if readable else None,'cer':distance/chars if chars else None,'mean_edit_distance':distance/readable if readable else None,
   'unreadable_f1':2*tp/(2*tp+fp+fn) if positives and (2*tp+fp+fn) else (0.0 if positives else None),
   'unreadable_f1_status':'measured' if positives else 'not_assessable_no_positive_unreadable_ground_truth',
   'unreadable_confusion':{'TP':tp,'FP':fp,'FN':fn,'TN':tn},'coverage':accepted/len(records) if records else None,
   'selective_reading_accuracy':accepted_correct/accepted if accepted else None,'correct_digits':correct,'reference_digits':chars,'exact_readings':exact,
   'definition':'Digit accuracy: aligned correctly matched GT characters / all GT characters; inserted characters penalized separately by CER. Reading metrics include readable rejections as errors. Unreadable is the positive class. Selective accuracy denominator includes ALL accepted images.'},per)
