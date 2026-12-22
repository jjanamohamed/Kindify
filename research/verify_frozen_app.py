"""Offline app smoke check using an isolated SQLite database."""
import torch
torch.set_num_threads(3)
import os,tempfile,requests, socket
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',GRADIO_ANALYTICS_ENABLED='False')
from kindify_history import HistoryStore
from unittest.mock import patch

def run():
    with tempfile.TemporaryDirectory() as tmp:
        db=Path(tmp)/'demo.sqlite3'
        with patch('kindify_history.HistoryStore',lambda: HistoryStore(db)):
            import app
        with socket.socket() as s:
            s.bind(('127.0.0.1',0))
            port=s.getsockname()[1]
        app.demo.queue().launch(server_name='127.0.0.1',server_port=port,prevent_thread_lock=True,inbrowser=False,quiet=True)
        try:
            assert requests.get(f'http://127.0.0.1:{port}',timeout=10).status_code==200
            from gradio_client import Client
            client=Client(f'http://127.0.0.1:{port}',verbose=False)
            k=app.get_predictor()
            assert k.ft_dir.name=='marbert_S4'
            for text in ['الرأي ده مش عجبني','I like this book','ana msh fahem','انا ma3andish وقت','انا مش happy']:
                html=app.classify(text,"all")
                row=HistoryStore(db).list_runs()[0]
                assert row['input_text']==text and 'kf-grid' in html,ascii(html[:300])
                batch,emb=k.predict_with_features([row['arabic_text']])
                direct=batch[0]
                direct['blend']=app.ensemble.combine(direct,k.ft_dir.name)
                direct['contextual']=app.contextual.classify(row['arabic_text'],emb,direct['blend'],k.ft_dir.name)
                assert row['results']==direct
                assert row['overall'] in html
                print(ascii(text),row['overall'],flush=True)
            assert app.selector.value=='contextual'
            html=app.classify(text)
            assert HistoryStore(db).list_runs()[0]['results']=={'contextual':direct['contextual']}
            for name in app.ORDER:
                html=client.predict(text,name,api_name='/classify')
                row=HistoryStore(db).list_runs()[0]
                assert row['results']=={name:direct[name]} and app.MODELS[name][0] in html
            assert 'Weighted Ensemble' in app.ensemble.metric_table()
            for text in ['', '123','🤔','!!!']:
                assert 'kf-grid' not in app.classify(text)
            with patch.object(app.X,'_english_to_arabic',side_effect=app.X.TranslationError('offline')):
                assert 'Translation failed' in app.classify('this is interesting')
            assert len(HistoryStore(db).list_runs())==11
            assert 'happy' in app.history_html()
            import csv
            import sys
            if len(sys.argv)>1:
                import pandas as pd
                df=pd.read_csv(sys.argv[1])
                df=df[df.domain.isin(['pairs','synthetic']) & df.category.isin(['threat','indirect'])]
                probes=Path('reports/diagnostic_inputs.txt').read_text('utf8').splitlines()[:2]
                logs=[]
                for t in probes+df.text.tolist():
                    html=client.predict(t,'contextual',api_name='/classify')
                    row=HistoryStore(db).list_runs()[0]
                    assert row['input_text']==t and 'Contextual Ensemble' in html
                    r=row['results']['contextual']
                    verdict='Toxic' if r['toxic'] else 'Safe'
                    assert row['overall']==verdict and ('Overall result: '+verdict) in html
                    logs.append([t,r['score'],r['threshold'],verdict])
                    if len(logs)%25==0:print('checked',len(logs),flush=True)
                live=pd.DataFrame(logs,columns=['text','score','threshold','verdict'])
                live.to_csv('live_results.csv',encoding='utf-8-sig',index=False)
                diff=abs(live.score.values[len(probes):]-df.mix.values)
                print('n, max error',len(diff),max(diff))
                assert max(diff)<1e-5
                assert ((live.verdict.values[len(probes):]=='Toxic')==(df.mix.values>=.25)).all()
                for t in probes:
                    html=client.predict(t,'all',api_name='/classify')
                    assert set(HistoryStore(db).list_runs()[0]['results'])==set(app.ORDER)
                    assert all(app.MODELS[n][0] in html for n in app.ORDER)
            print('HTTP 200, offline model parity, routing, failures and SQLite OK')
        finally:
            app.demo.close()

if __name__=='__main__': run()
