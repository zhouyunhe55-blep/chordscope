import pytest
from app.chords import normalize,parse
@pytest.mark.parametrize('raw,expected',[('C5','C:5'),('C/E','C:maj/E'),('Dm7b5','D:hdim7'),('G7b9','G:7b9'),('Cmaj9','C:maj9'),('Am','A:min'),('Db13','Db:13'),('N','N'),('nonsense',None)])
def test_labels(raw,expected): assert normalize(raw)==expected

def test_preserve_unknown():
 c=parse('[0.5s] C5\n[2s] Gibberish',4)
 assert c[0]['label']=='X' and c[0]['end']==.5
 assert c[-1]['raw_label']=='Gibberish' and c[-1]['parse_status']=='unsupported'

@pytest.mark.parametrize('text',['[2s] C\n[1s] G','[4s] C','[0s] C\nextra'])
def test_invalid(text):
 with pytest.raises(ValueError):parse(text,4)
