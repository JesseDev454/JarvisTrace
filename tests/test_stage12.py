import base64
import hashlib
import shutil
from pathlib import Path
from unittest.mock import patch
import tempfile
import threading
import unittest

from fastapi.testclient import TestClient
from src.stage12 import PlaybackCatalog, SearchRequest, create_app
from src.stage12_workspace import session_token_hash
from tests.test_hybrid_search import visual


class MemoryWorkspaceStore:
    def __init__(self, catalog):
        self.catalog=catalog
        self.user={'id':'test-admin','display_name':'Test Admin','email':'admin@example.test',
                   'role':'administrator','cameras':['CAM']}
        self.token_hash=session_token_hash('test-session')

    def session_user(self, token_hash):
        return self.user if token_hash==self.token_hash else None

    def user_count(self): return 1
    def allowed_cameras(self,user): return ['CAM']

    def list_recording_metadata(self,user):
        return [dict(video_id=row['video_id'],camera_id=row['camera_id'],duration_seconds=row['duration_seconds'],
                     filename=row['video_id']+'.mp4',source_type='upload',status='ready',
                     capture_start_utc=None,capture_timezone=None,coverage_start_seconds=0,
                     coverage_end_seconds=row['duration_seconds']) for row in self.catalog.items.values()]


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.video=self.root/'test.mp4'
        self.payload=b'0123456789'*100
        self.video.write_bytes(self.payload)
        self.sha=hashlib.sha256(self.payload).hexdigest()
        self.row=dict(video_id='a',camera_id='CAM',source_sha256=self.sha,
                      source_video_path=str(self.video),duration_seconds=10)
        self.catalog=PlaybackCatalog([self.row],[self.root])
        self.calls=[]
        def search(query,**kwargs):
            self.calls.append((query,kwargs))
            hit=dict(self.row,start_seconds=4,end_seconds=8,rrf_score=.02,
                     channels={'visual':{'rank':1,'rrf_contribution':.02,'evidence':[
                         dict(visual(5),image_path='secret.png',source_video_path=str(self.video))]}})
            return dict(comparison={m:[hit] for m in ('visual','text','hybrid')},
                        limitations='not confidence',candidate_counts={'visual':1,'text':0},
                        text_diagnostics={'excluded_sources':[]})
        self.store=MemoryWorkspaceStore(self.catalog)
        self.client=self.make_client(search)
        self.client.cookies.set('jarvistrace_session','test-session')
        self.addCleanup(self.client.close)

    def make_client(self,search_fn):
        client=TestClient(create_app(catalog=self.catalog,search_fn=search_fn,store=self.store),
                          base_url='http://127.0.0.1',client=('127.0.0.1',1234))
        client.cookies.set('jarvistrace_session','test-session')
        return client

    @unittest.skipUnless(shutil.which('ffmpeg'), 'Requires local FFmpeg for decoded timeline previews')
    def test_timeline_preview_binds_timestamps_and_rechecks_warm_cache_access(self):
        from src.timeline_preview import _render

        encoded = (Path(__file__).parents[1] / 'frontend/tests/fixtures/tiny.mp4.b64').read_text()
        source = base64.b64decode(encoded)
        self.video.write_bytes(source)
        row = dict(self.row, source_sha256=hashlib.sha256(source).hexdigest(), duration_seconds=1)
        catalog = PlaybackCatalog([row], [self.root])
        store = MemoryWorkspaceStore(catalog)
        store.user['role'] = 'investigator'
        media_id = next(iter(catalog.items))
        path = f'/media/{media_id}/timeline-preview'
        with TestClient(create_app(catalog=catalog, store=store), base_url='http://127.0.0.1',
                        client=('127.0.0.1', 1234)) as client, patch('src.timeline_preview._render', wraps=_render) as render:
            self.assertEqual(client.get(path, params={'at_ms': 0}).status_code, 401)
            client.cookies.set('jarvistrace_session', 'test-session')
            invalid = client.get(path, params={'at_ms': 1000})
            self.assertEqual(invalid.status_code, 422)
            first = client.get(path, params={'at_ms': 0})
            self.assertEqual(first.status_code, 200, first.text if first.status_code != 200 else '')
            self.assertEqual(first.headers['X-Preview-Cache'], 'miss')
            self.assertEqual(first.headers['Content-Type'], 'image/jpeg')
            self.assertEqual(float(first.headers['X-Presentation-Seconds']), 0)
            self.assertIn('no-store', first.headers['Cache-Control'])
            again = client.get(path, params={'at_ms': 499})
            self.assertEqual(again.headers['X-Preview-Cache'], 'hit')
            self.assertEqual(first.content, again.content)
            self.assertEqual(render.call_count, 1)
            store.user['cameras'] = []
            self.assertEqual(client.get(path, params={'at_ms': 0}).status_code, 403)
            store.user['cameras'] = ['CAM']
            self.video.write_bytes(b'changed')
            self.assertEqual(client.get(path, params={'at_ms': 0}).status_code, 404)
            self.assertEqual(render.call_count, 1)

    def test_object_preview_is_opt_in_scoped_and_bound_to_unchanged_source(self):
        store = MemoryWorkspaceStore(self.catalog)
        store.user['role'] = 'investigator'
        url = '/api/object-preview/' + next(iter(self.catalog.items))
        with patch.dict('os.environ', JARVISTRACE_ECHO_WEIGHTS='offline.pt'), patch(
            'src.echo_preview.PreviewDetector.detect', return_value={'observations': []}
        ) as detect, TestClient(create_app(catalog=self.catalog, store=store),
                               base_url='http://127.0.0.1', client=('127.0.0.1',1234)) as client:
            def get(end=4):
                return client.get(url, params={'start':0, 'end':end})
            self.assertEqual(get().status_code,401)
            client.cookies.set('jarvistrace_session','test-session')
            self.assertEqual(get(5).status_code,422)
            self.assertEqual(get().json()['source_sha256'],self.sha)
            self.assertEqual(get().status_code,200)
            self.assertEqual(detect.call_count,1)
            store.user['cameras'] = []
            self.assertEqual(get().status_code,403)
            store.user['cameras'] = ['CAM']
            self.video.write_bytes(b'changed')
            self.assertEqual(get().status_code,404)

    def test_object_preview_requires_same_class_neighbors_and_unambiguous_boxes(self):
        from src.echo_preview import corroborate
        hit = (.9,[1,1,20,20])
        far = (.9,[30,1,50,20])
        rows = [(0,{'bottle':[hit]}),(.04,{'bottle':[hit]}),(.08,{'bottle':[far]}),
                (.12,{'bottle':[far,hit]}),(.16,{'chair':[hit]}),(.8,{'chair':[hit]})]
        self.assertEqual([r['seconds'] for r in corroborate(rows)], [0,.04])

    def test_search_filters_mode_and_private_paths(self):
        r=self.client.post('/api/search',json={'query':' bag ','mode':'visual',
              'camera_id':'CAM','start_seconds':4,'end_seconds':8})
        self.assertEqual(r.status_code,200)
        data=r.json(); hit=data['results'][0]
        self.assertTrue(hit['playback_url'].startswith('/media/'))
        self.assertNotIn(str(self.video),r.text)
        self.assertNotIn('secret.png',r.text)
        self.assertEqual(self.calls[0][0],'bag')
        self.assertEqual(self.calls[0][1]['text_weight'],0)
        self.assertEqual(self.calls[0][1]['start_seconds'],4)
        self.assertEqual(r.json()['result_status'],'matches')

    def test_search_reports_no_strong_match_separately_from_no_candidates(self):
        from unittest.mock import patch
        received={}
        def weak_search(query,**kwargs):
            received.update(kwargs)
            return dict(comparison={'hybrid':[]},raw_window_counts={'hybrid':3},
                        limitations='ranked',candidate_counts={'visual':20,'text':0},
                        text_diagnostics={})
        with patch.dict('os.environ',{
            'JARVISTRACE_MIN_VISUAL_SIMILARITY':'0.28',
            'JARVISTRACE_MIN_TEXT_SIMILARITY':'0.47',
        }), self.make_client(weak_search) as client:
            response=client.post('/api/search',json={'query':'a blue case'})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['result_status'],'no_strong_match')
        self.assertEqual(response.json()['results'],[])
        self.assertEqual(response.json()['raw_window_counts']['hybrid'],3)
        self.assertEqual(received['min_visual_similarity'],.28)
        self.assertEqual(received['min_text_similarity'],.47)

    def test_unavailable_recording_is_removed_from_search(self):
        self.video.unlink()
        response=self.client.post('/api/search',json={'query':'bag'})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['results'],[])
        self.assertEqual(response.json()['result_status'],'footage_unavailable')

    def test_existing_thumbnail_link_stops_working_after_original_disappears(self):
        image=self.root/'thumb.png'
        from PIL import Image
        Image.new('RGB',(24,18),(0,85,80)).save(image)

        def search(query,**kwargs):
            evidence=dict(image_path=str(image),image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
            hit=dict(self.row,channels={'visual':{'evidence':[evidence]}})
            return dict(comparison={'hybrid':[hit]},limitations='',candidate_counts={},text_diagnostics={})

        app=create_app(catalog=self.catalog,search_fn=search,store=self.store,roots=[self.root])
        with TestClient(app,base_url='http://127.0.0.1',client=('127.0.0.1',1234)) as client:
            client.cookies.set('jarvistrace_session','test-session')
            result=client.post('/api/search',json={'query':'bag'}).json()['results'][0]
            url=result['channels']['visual']['evidence'][0]['evidence_url']
            response=client.get(url)
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.headers['content-type'],'image/webp')
            original_role=self.store.user['role']
            self.store.user.update(role='investigator',cameras=['OTHER'])
            self.assertEqual(client.get(url).status_code,403)
            self.store.user.update(role=original_role,cameras=['CAM'])
            self.assertEqual(client.get(url).status_code,200)
            self.video.unlink()
            self.assertEqual(client.get(url).status_code,404)
            self.assertTrue(image.is_file())

    def test_recording_poster_is_scoped_and_bound_to_verified_evidence(self):
        from PIL import Image

        image=self.root/'frame.png'
        Image.new('RGB',(640,360),(0,85,80)).save(image)
        evidence=dict(image_path=str(image),image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
        media_id=next(iter(self.catalog.items))
        url=f'/media/{media_id}/poster'
        app=create_app(catalog=self.catalog,store=self.store,roots=[self.root])
        with TestClient(app,base_url='http://127.0.0.1',client=('127.0.0.1',1234)) as client, \
                patch.object(self.store,'recording_poster',return_value=evidence,create=True) as lookup:
            self.assertEqual(client.get(url).status_code,401)
            client.cookies.set('jarvistrace_session','test-session')
            self.store.user.update(role='investigator',cameras=['OTHER'])
            self.assertEqual(client.get(url).status_code,403)
            lookup.assert_not_called()
            self.store.user['cameras']=['CAM']
            poster=client.get(url)
            self.assertEqual(poster.status_code,200)
            self.assertEqual(poster.headers['content-type'],'image/jpeg')
            lookup.assert_called_once_with('a','CAM',self.sha)
            image.write_bytes(b'changed')
            self.assertEqual(client.get(url).status_code,404)
            self.video.unlink()
            self.assertEqual(client.get(url).status_code,404)

    def test_versioned_cosine_floors_are_opt_in(self):
        from unittest.mock import patch
        body=dict(query='bag',semantic_sources=['context'],semantic_thresholds={'context':.3})
        self.assertEqual(self.client.post('/api/search',json=body).status_code,422)
        with patch('src.phase4_semantic.search',return_value=dict(results=[],total=0,raw_total=1)) as search:
            response=self.client.post('/api/search',json=dict(body,threshold_version='cosine-floor-v1'))
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['result_status'],'no_strong_match')
        self.assertEqual(search.call_args.kwargs['channel_minimums'],{'context':.3})

    def test_movement_history_disables_experimental_events_and_obeys_retention(self):
        import json
        from unittest.mock import patch

        media_id=next(iter(self.catalog.items))
        with patch.dict('os.environ',{'JARVISTRACE_MOVEMENT_REPORT_ROOT':str(self.root)}):
            metadata=dict(recording_id='a',camera_id='CAM',source_sha256=self.sha,
                algorithm='movement-v1',histories={'bag':dict(category='backpack')},
                events=[dict(type='moving',object_track='bag'),
                        dict(type='possible_co_movement',object_track='bag',person_track='p'),
                        dict(type='possible_co_movement',object_track='bag')])
            path=self.root/(media_id+'.json')
            path.write_text(json.dumps(metadata),encoding='utf-8')
            url='/api/recording-history/'+media_id
            response=self.client.get(url,params={'movement':'moving','category':'backpack'})
            self.assertEqual(response.status_code,200)
            self.assertEqual([event['type'] for event in response.json()['events']],['moving'])
            unfiltered=self.client.get(url)
            self.assertEqual([event['type'] for event in unfiltered.json()['events']],['moving'])
            self.store.user.update(role='investigator',cameras=['OTHER'])
            self.assertEqual(self.client.get(url).status_code,403)
            self.assertEqual(self.client.get(url+'/thumbnail/bag').status_code,403)
            self.store.user['cameras']=['CAM']
            self.assertEqual(self.client.get(url+'/thumbnail/bag').status_code,404)
            metadata['histories']['bag']={}
            path.write_text(json.dumps(metadata),encoding='utf-8')
            self.assertEqual(self.client.get(url,params={'category':'backpack'}).status_code,404)
            self.video.unlink()
            self.assertEqual(self.client.get(url).status_code,404)
            self.assertTrue(path.is_file())

    def test_ranges_head_invalid_ranges_and_unknown_ids(self):
        item=self.client.get('/api/recordings').json()['recordings'][0]
        url=item['playback_url']
        r=self.client.get(url,headers={'Range':'bytes=10-19'})
        self.assertEqual(r.status_code,206)
        self.assertEqual(r.content,self.payload[10:20])
        self.assertEqual(r.headers['content-range'],'bytes 10-19/1000')
        self.assertEqual(self.client.head(url).headers['content-length'],'1000')
        self.assertEqual(self.client.get(url,headers={'Range':'bytes=1001-'}).status_code,416)
        self.assertEqual(self.client.get('/media/not-known').status_code,404)
        self.assertEqual(self.client.get(url,headers={'Range':'bytes=-7'}).content,self.payload[-7:])
        self.assertEqual(self.client.get(url,headers={'Range':'bytes=990-'}).content,self.payload[990:])
        self.assertEqual(self.client.get(url,headers={'Range':'bytes=0-1','If-Range':'"old"'}).status_code,200)
        for value in ('bytes=-0','bytes=3-2','bytes=0-1,3-4','garbage'):
            self.assertEqual(self.client.get(url,headers={'Range':value}).status_code,416)

    def test_serves_verified_snapshot_if_source_replaced_after_verification(self):
        import src.stage12 as module
        original=module.verified_snapshot
        def replace_after(*args):
            snapshot=original(*args)
            self.video.write_bytes(b'replacement during response')
            return snapshot
        url=self.catalog.recordings()[0]['playback_url']
        with patch('src.stage12.verified_snapshot',side_effect=replace_after):
            self.assertEqual(self.client.get(url).content,self.payload)

    def test_source_replacement_and_outside_root_are_rejected(self):
        url=self.client.get('/api/recordings').json()['recordings'][0]['playback_url']
        self.video.write_bytes(b'replaced source')
        self.assertEqual(self.client.get(url).status_code,409)
        self.video.unlink()
        self.assertEqual(self.client.get(url).status_code,409)
        denied=PlaybackCatalog([self.row],[self.root/'other'])
        self.assertEqual(denied.recordings(),[])

    def test_validation_and_cross_origin_requests(self):
        for body in ({'query':' '},{'query':'bag','end_seconds':2,'start_seconds':4},
                     {'query':'bag','mode':'unknown'}):
            self.assertEqual(self.client.post('/api/search',json=body).status_code,422)
        with self.assertRaises(ValueError):
            SearchRequest(query='bag',start_seconds=float('inf'))
        self.assertEqual(self.client.post('/api/search',json={'query':'bag'},
                          headers={'Origin':'https://untrusted.example'}).status_code,403)
        self.assertEqual(self.client.get('/',headers={'Host':'untrusted.example'}).status_code,400)

    def test_page_and_empty_search_error_state(self):
        self.assertEqual(self.client.get('/').status_code,200)
        def broken(*args,**kwargs): raise RuntimeError('secret password')
        with self.make_client(broken) as c:
            with patch('src.stage12.log_event') as diagnostics:
                r=c.post('/api/search',json={'query':'bag'})
            self.assertEqual(r.status_code,503)
            self.assertNotIn('secret password',r.text)
            spans = [call.kwargs for call in diagnostics.call_args_list if call.args == ('request_measurement',)]
            self.assertEqual(spans[0]['request_id'], r.headers['X-JarvisTrace-Request-ID'])
            self.assertEqual(spans[0]['reason'], 'search_execution_error')
            self.assertEqual(spans[0]['error_type'], 'RuntimeError')

    def test_empty_results_and_busy_search(self):
        entered=threading.Event(); release=threading.Event()
        def slow(*args,**kwargs):
            entered.set()
            if not release.wait(5): raise RuntimeError('test timeout')
            return dict(comparison={'hybrid':[]},candidate_counts={'visual':0,'text':0},
                        limitations='test',text_diagnostics={})
        with self.make_client(slow) as c:
            responses=[]
            worker=threading.Thread(target=lambda:responses.append(c.post('/api/search',json={'query':'bag'})))
            worker.start()
            try:
                self.assertTrue(entered.wait(3))
                with patch('src.stage12.log_event') as diagnostics:
                    busy = c.post('/api/search',json={'query':'bag'})
                self.assertEqual(busy.status_code,503)
                self.assertEqual(busy.json()['detail'], 'A search is already running. Try again shortly.')
                self.assertEqual(diagnostics.call_args.kwargs['request_id'], busy.headers['X-JarvisTrace-Request-ID'])
                self.assertEqual(diagnostics.call_args.kwargs['reason'], 'search_busy')
            finally:
                release.set();worker.join(5)
            self.assertEqual(responses[0].json()['results'],[])
            self.assertEqual(responses[0].json()['result_status'],'no_candidates')

    def test_queued_search_rechecks_camera_access_before_execution(self):
        from src.search_admission import SearchAdmission

        entered=threading.Event()
        released=threading.Event()
        queued=threading.Event()
        calls=[]
        def search(text, **_):
            calls.append(text)
            if text=='holding':
                entered.set()
                if not released.wait(4):
                    raise RuntimeError('test wait expired')
            return dict(comparison={'hybrid':[]},candidate_counts={},limitations='',text_diagnostics={})

        self.store.user.update(role='investigator',cameras=['CAM'])
        first_thread=[]
        second_thread=[]
        class ObservedAdmission(SearchAdmission):
            async def acquire(self, disconnected):
                async def check():
                    queued.set()
                    return await disconnected()
                return await super().acquire(check)

        with patch('src.stage12.SearchAdmission',ObservedAdmission), self.make_client(search) as client:
            first=threading.Thread(target=lambda:first_thread.append(
                client.post('/api/search',json={'query':'holding','camera_id':'CAM'})))
            second=threading.Thread(target=lambda:second_thread.append(
                client.post('/api/search',json={'query':'queued','camera_id':'CAM'})))
            first.start()
            try:
                self.assertTrue(entered.wait(2))
                second.start()
                self.assertTrue(queued.wait(2))
                self.store.user['cameras']=[]
            finally:
                released.set()
                first.join(4)
                second.join(4)
            self.assertEqual(first_thread[0].status_code,200)
            self.assertEqual(second_thread[0].status_code,403)
            self.assertEqual(calls,['holding'])
