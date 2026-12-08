"""算法、数据隔离、异常值与真实 Streamlit 输出的定向验证。"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from streamlit.testing.v1 import AppTest
from src.linear_regression import LinearRegressionGD
from src.metrics import regression_metrics
from src.data_loader import load_houses, split_rows, prepare, sample_rows, add_outliers, DATA_PATH, ROOT
from src.workflow import run_condition, filter_outliers


class ModelTests(unittest.TestCase):
    def test_known_line(self):
        model=LinearRegressionGD().fit([1,2,3,4],[5,8,11,14])
        self.assertAlmostEqual(model.w,3,places=10)
        self.assertAlmostEqual(model.b,2,places=10)

    def test_scalar_prediction(self):
        self.assertAlmostEqual(LinearRegressionGD().fit([1,2,3],[5,8,11]).predict(10),32)

    def test_batch_prediction(self):
        np.testing.assert_allclose(LinearRegressionGD().fit([1,2,3],[5,8,11]).predict([4,5]),[14,17])

    def test_untrained(self):
        with self.assertRaises(ValueError): LinearRegressionGD().predict(1)

    def test_empty(self):
        with self.assertRaises(ValueError): LinearRegressionGD().fit([],[])

    def test_insufficient(self):
        with self.assertRaises(ValueError): LinearRegressionGD().fit([1],[2])

    def test_constant_feature(self):
        with self.assertRaises(ValueError): LinearRegressionGD().fit([1,1],[2,3])

    def test_invalid_vectors(self):
        for x,y in (([1,2],[1]),([1,float('nan')],[1,2]),([[1],[2]],[1,2]),(['a',2],[1,2])):
            with self.subTest(x=x), self.assertRaises(ValueError): LinearRegressionGD().fit(x,y)

    def test_invalid_parameters(self):
        for rate,steps in ((0,2),(2,2),(-1,2),(.18,0),(.18,1.5),(float('nan'),2)):
            with self.subTest(rate=rate,steps=steps),self.assertRaises(ValueError): LinearRegressionGD(rate,steps)

    def test_invalid_prediction(self):
        model=LinearRegressionGD().fit([1,2],[3,4])
        for value in ([],float('inf'),'bad'):
            with self.subTest(value=value),self.assertRaises(ValueError): model.predict(value)

    def test_independent_lstsq(self):
        r=run_condition(load_houses())
        expected=np.linalg.lstsq(np.column_stack((r['x'],np.ones(len(r['x'])))),r['y'],rcond=None)[0]
        np.testing.assert_allclose([r['model'].w,r['model'].b],expected,atol=1e-10)

    def test_training_loss_decreases(self):
        r=run_condition(load_houses())
        self.assertTrue(np.all(np.diff(r['model'].loss)<=1e-13))
        self.assertLess(r['model'].loss[-1],r['model'].loss[0])


class MetricTests(unittest.TestCase):
    def test_mae(self): self.assertAlmostEqual(regression_metrics([1,2,3],[1,4,2])['mae'],1)
    def test_mse(self): self.assertAlmostEqual(regression_metrics([1,2,3],[1,4,2])['mse'],5/3)
    def test_rmse(self): self.assertAlmostEqual(regression_metrics([1,2,3],[1,4,2])['rmse'],(5/3)**.5)
    def test_r2(self): self.assertAlmostEqual(regression_metrics([1,2,3],[1,4,2])['r2'],-1.5)
    def test_perfect_r2(self): self.assertEqual(regression_metrics([1,2,3],[1,2,3])['r2'],1)
    def test_undefined_r2(self): self.assertIsNone(regression_metrics([2,2],[1,2])['r2'])
    def test_invalid_metrics(self):
        for a,p in (([],[]),([1],[1,2]),([1],[float('nan')])):
            with self.subTest(a=a,p=p),self.assertRaises(ValueError):regression_metrics(a,p)


class DataTests(unittest.TestCase):
    def setUp(self): self.rows=load_houses()
    def test_load(self):
        self.assertEqual(len(self.rows),30)
        self.assertEqual(sum(r['area'] is None for r in self.rows),1)
    def test_source_split(self):
        train,test=split_rows(self.rows)
        self.assertEqual((len(train),len(test)),(23,6))
        self.assertFalse({r['id'] for r in train}&{r['id'] for r in test})
    def test_invalid_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bad.json'
            for data in ([],[{'area':5,'price':-1,'split':'train'}],[{'price':5,'split':'test'}]):
                path.write_text(json.dumps(data),encoding='utf-8')
                with self.assertRaises(ValueError): load_houses(path)
    def test_train_only_imputation(self):
        train,test=split_rows(self.rows)
        *_,fill=prepare(train,test)
        changed=[dict(r,area=99999,price=-99999) for r in test]
        self.assertEqual(prepare(train,changed)[-1],fill)
        self.assertAlmostEqual(fill,98.1)
    def test_all_missing(self):
        with self.assertRaises(ValueError):prepare([{'area':None,'price':1}],[])
    def test_seed_reproducible(self):
        train,_=split_rows(self.rows)
        self.assertEqual(sample_rows(train,6,10),sample_rows(train,6,10))
        self.assertEqual(sample_rows(train,6,10),sample_rows(train,12,10)[:6])
        self.assertNotEqual(sample_rows(train,6,10),sample_rows(train,6,11))
    def test_invalid_count(self):
        train,_=split_rows(self.rows)
        with self.assertRaises(ValueError): sample_rows(train,40)
    def test_original_unchanged(self):
        before=hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
        saved=json.dumps(self.rows,sort_keys=True)
        run_condition(self.rows,condition='filtered')
        self.assertEqual(saved,json.dumps(self.rows,sort_keys=True))
        self.assertEqual(before,hashlib.sha256(DATA_PATH.read_bytes()).hexdigest())
    def test_no_test_label_leakage(self):
        a=run_condition(self.rows,condition='filtered')
        altered=[dict(r,price=r['price']*10) if r['split']=='test' else dict(r) for r in self.rows]
        b=run_condition(altered,condition='filtered')
        self.assertEqual((a['model'].w,a['model'].b,a['fill'],a['screening']),
                         (b['model'].w,b['model'].b,b['fill'],b['screening']))
    def test_detector_ignores_artificial_marker(self):
        train,_=split_rows(self.rows)
        augmented=add_outliers(train)
        screened,info=filter_outliers(augmented)
        unmarked=[{k:v for k,v in r.items() if k!='synthetic'} for r in augmented]
        self.assertEqual(info,filter_outliers(unmarked)[1])
        self.assertTrue(set(info['removed_ids']).issuperset({-1,-2}))


class InterfaceTests(unittest.TestCase):
    def test_ui_prediction_and_metrics(self):
        app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=40)
        self.assertEqual(len(app.exception),0)
        expected=run_condition(load_houses())
        self.assertEqual(app.metric[0].value,f"{expected['model'].predict(100):.2f}")
        for metric,key in zip(app.metric[1:],('mae','mse','rmse','r2')):
            self.assertEqual(metric.value,f"{expected['metrics'][key]:.4f}")
        app.number_input[0].set_value(120.0).run()
        self.assertEqual(app.metric[0].value,f"{expected['model'].predict(120):.2f}")
    def test_ui_condition_updates(self):
        app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=40)
        app.checkbox[0].check().run()
        expected=run_condition(load_houses(),condition='added')
        self.assertEqual(app.metric[0].value,f"{expected['model'].predict(100):.2f}")
        app.checkbox[1].check().run()
        expected=run_condition(load_houses(),condition='filtered')
        self.assertEqual(app.metric[3].value,f"{expected['metrics']['rmse']:.4f}")
        app.slider[0].set_value(12).run()
        expected=run_condition(load_houses(),12,condition='filtered')
        self.assertEqual(app.metric[0].value,f"{expected['model'].predict(100):.2f}")


if __name__=='__main__': unittest.main()
