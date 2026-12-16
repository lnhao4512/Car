// Chay COCO-SSD o luong rieng de viec nhan dien khong lam khung hinh gui len server bi khung.
importScripts('/static/vendor/tf.min.js', '/static/vendor/coco-ssd.min.js');
let model = null;
onmessage = async ({data}) => {
  try {
    if (data.init) {
      if (!await tf.setBackend('webgl')) throw new Error('Worker không dùng được WebGL');
      await tf.ready();
      model = await cocoSsd.load({modelUrl: '/static/vendor/coco/model.json'});
      postMessage({id: data.id, preds: []});
    } else {
      const preds = await model.detect(data.bitmap, 20);
      data.bitmap.close();
      postMessage({id: data.id, preds});
    }
  } catch (e) { postMessage({id: data.id, error: String(e && e.message || e)}); }
};
