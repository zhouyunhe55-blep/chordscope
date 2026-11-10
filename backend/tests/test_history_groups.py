import importlib
import json
from fastapi.testclient import TestClient


def test_history_groups_by_parent_not_filename(tmp_path,monkeypatch):
    monkeypatch.setenv('CHORDSCOPE_DATA',str(tmp_path))
    from app import main
    importlib.reload(main)
    with TestClient(main.app) as client:
        with main.db() as c:
            for id,name in [('song-a','same.mp3'),('song-b','same.mp3'),('voice','vocals · same.mp3'),('band','instrumental · same.mp3')]:
                c.execute('INSERT INTO assets VALUES(?,?,?,?,?)',(id,name,100,'fixture.wav',10))
            for id,asset,result in [('a','song-a',None),('b','song-b',None),('v','voice',{'parent_asset_id':'song-a','source_track':'vocals'}),('i','band',{'parent_asset_id':'song-a','source_track':'instrumental'})]:
                c.execute('INSERT INTO analyses(id,asset_id,style,engine,status,created,result) VALUES(?,?,?,?,?,?,?)',(id,asset,'rock','chordformer','succeeded',20,json.dumps(result) if result else None))
        rows={r['id']:r for r in client.get('/api/analyses').json()}
        assert rows['v']['root_asset_id']==rows['i']['root_asset_id']==rows['a']['root_asset_id']=='song-a'
        assert rows['b']['root_asset_id']=='song-b'
        assert rows['v']['track']=='vocals' and rows['i']['track']=='instrumental'
        assert rows['v']['recording_name']=='same.mp3' and rows['a']['track']=='original'
