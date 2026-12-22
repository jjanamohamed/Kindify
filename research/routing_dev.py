"""Development checks of transcription, independent of toxicity labels."""
from kindify_extras import normalize,to_arabic
CASES=[
('انا mafeesh وقت','انا مفيش وقت'),
('ده mosh صح','ده مش صح'),
('انا mesh موافق','انا مش موافق'),
('ده mafeish فرق','ده مفيش فرق'),
('انا ma3andish وقت','انا معنديش وقت'),
('انا ma3ndesh وقت','انا معنديش وقت'),
('هاد machi صحيح','هاد ماشي صحيح'),
('هذا moosh حل','هذا مش حل'),
('انا msh fahem','انا مش فاهم'),
('هو mish هنا','هو مش هنا'),
('انا ma3andesh اعتراض','انا معنديش اعتراض'),
('هو مش 3aref','هو مش عارف')]
if __name__=='__main__':
    hits=[]
    for x,y in CASES:
        t,_=to_arabic(normalize(x))
        hits.append(t==y)
        print(ascii(x),ascii(t),t==y,flush=True)
    print(sum(hits),len(hits))
