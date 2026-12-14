"""Guard selection from evaluation labels and preserve source archive offsets."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile, ZIP_STORED

import numpy as np
from PIL import Image
from evaluation.core import sha256_file, write_json
from scripts.prepare_external_building_study import ZipTailView, crop_pair
from scripts.evaluate_external_building import reference_only, freeze_selection


class ExternalProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path('work/mcp-temp'))
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()

    def test_zip_tail_retains_absolute_member_offsets(self):
        buffer=BytesIO()
        with ZipFile(buffer,'w',compression=ZIP_STORED) as archive:
            archive.writestr('before',b'a'*8192)
            archive.writestr('after',b'b'*8192)
        raw=buffer.getvalue()
        with ZipFile(BytesIO(raw)) as archive:expected=[(i.filename,i.header_offset) for i in archive.infolist()]
        with ZipFile(ZipTailView(raw[-512:],len(raw))) as archive:
            actual=[(i.filename,i.header_offset) for i in archive.infolist()]
        self.assertEqual(actual,expected)

    def test_reference_selection_never_opens_test_labels(self):
        samples=[]; rows=[]
        for domain in ['s2looking','valaiscd']:
            label=self.root/f'{domain}.png'; mask=self.root/f'{domain}-mask.png'
            Image.fromarray(np.ones((2,2),np.uint8)).save(label)
            Image.fromarray(np.ones((2,2),np.uint8)).save(mask)
            samples.append({'dataset_id':domain,'id':'ref','role':'reference','files':{'label':str(label)},
                            'sha256':{'label':sha256_file(label)},'foreground':1})
            samples.append({'dataset_id':domain,'id':'test','role':'evaluation','files':{'label':str(self.root/'must-not-open.png')}})
            rows.append({'dataset_id':domain,'id':'ref','mask':str(mask),'mask_sha256':sha256_file(mask),'inference_seconds':1})
        study={'samples':samples,'models':{'tiny':{'tool':'rs_tiny'}}}
        write_json(self.root/'study.json',study)
        write_json(self.root/'tiny.json',{'study_sha256':sha256_file(self.root/'study.json'),'rows':rows})
        scores,refs=reference_only(study,self.root)
        self.assertEqual([r['reference']['f1'] for r in scores],[1,1])
        self.assertEqual(len(refs),2)

    def test_test_scores_do_not_change_frozen_fixed_baseline(self):
        study={'models':{'a':{'tool':'rs_a'},'b':{'tool':'rs_b'}},'samples':[{'dataset_id':d} for d in ['s2looking','valaiscd']],
               'reference_f1_floor':0}
        write_json(self.root/'study.json',study)
        scores=[{'tool':t,'dataset_id':d,'reference':{'f1':f},'reference_count':10,'evaluation':{'f1':1-f}}
                for d in ['s2looking','valaiscd'] for t,f in [('rs_a',.8),('rs_b',.6)]]
        refs=[{'tool':r['tool'],'dataset_id':r['dataset_id'],'metrics':r['reference'],'mean_inference_seconds':1} for r in scores]
        first=freeze_selection(scores,refs,study,self.root)
        for r in scores:r['evaluation']['f1']=0
        second=freeze_selection(scores,refs,study,self.root)
        self.assertEqual(first,second)
        self.assertEqual(first['global_best'],'rs_a')

    def test_crops_are_source_deterministic_without_resizing(self):
        files={}
        for phase in ['before','after','label']:
            path=self.root/f'{phase}.png'
            Image.fromarray(np.zeros((1024,1024,3),np.uint8) if phase!='label' else np.zeros((1024,1024),np.uint8)).save(path)
            files[phase]=str(path)
        row={'source_id':'source-one','files':files,'sha256':{k:sha256_file(v) for k,v in files.items()}}
        result=crop_pair(row,self.root,'evaluation')
        self.assertEqual(len(result),2)
        self.assertEqual(len({tuple(r['crop_box']) for r in result}),2)
        for r in result:
            with Image.open(r['files']['before']) as image:self.assertEqual(image.size,(256,256))

if __name__=='__main__':unittest.main()
