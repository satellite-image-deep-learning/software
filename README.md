<div align="center">
  <p>
    <a href="https://www.satellite-image-deep-learning.com/">
        <img src="logo.png" width="700">
    </a>
</p>
  <h2>Software for working with satellite & aerial imagery ML datasets.</h2>

# 👉 [satellite-image-deep-learning.com](https://www.satellite-image-deep-learning.com/) 👈

</div>

**How to use this repository:** if you know exactly what you are looking for (e.g. you have the paper name) you can `Control+F` to search for it in this page (or search in the raw markdown).

[**Software usability**](USABILITY.md) · 🟢 Ready to try · 🟡 Extra steps or uncertainty · 🔴 Blocked

An LLM reviewed setup instructions, dependencies, licences and maintenance. We haven’t run the software. Unmarked entries are unrated. See the [assessments](USABILITY.csv).

## Contents
* [Deep learning frameworks](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#deep-learning-frameworks)
* [Image dataset creation](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#image-dataset-creation)
* [Image chipping/tiling & merging predictions](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#image-chippingtiling--merging-predictions)
* [Image processing, handling, manipulation](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#image-processing-handling-manipulation)
* [Image augmentation packages](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#image-augmentation-packages)
* [SpatioTemporal Asset Catalog specification (STAC)](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#spatiotemporal-asset-catalog-specification-stac)
* [OpenStreetMap](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#openstreetmap)
* [QGIS](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#qgis)
* [Jupyter](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#jupyter)
* [Streamlit](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#streamlit)
* [Gradio](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#gradio)
* [Agents](https://github.com/satellite-image-deep-learning/software?tab=readme-ov-file#agents)

# Deep learning frameworks
* 🟢 [TorchGeo](https://github.com/microsoft/torchgeo) -> PyTorch library providing datasets, samplers, transforms, and pre-trained models specific to geospatial data. 📺 YouTube: [TorchGeo with Caleb Robinson](https://youtu.be/ET8Hb_HqNJQ)
* 🟢 [rastervision](https://rastervision.io/) -> An open source Python framework for building computer vision models on aerial, satellite, and other large imagery sets. 📺 YouTube: [Raster Vision with Adeel Hassan](https://youtu.be/hH59fQ-HhZg)
* 🟢 [rslearn](https://github.com/allenai/rslearn) -> from Allenai, a tool for developing remote sensing datasets and models.
* 🟢 [jeo](https://github.com/google-deepmind/jeo) -> Jax model training lib for Earth Observation, by Deepmind
* 🟢 [GeoDeep](https://github.com/uav4geo/GeoDeep) -> Free and open source library for AI object detection and semantic segmentation in geospatial rasters.
* 🟢 [sits](https://github.com/e-sensing/sits) -> Satellite image time series in R. 📺 YouTube: [Satellite image time series with Gilberto Camara](https://youtu.be/0_wt_m6DoyI)
* 🟢 [ConfigILM](https://github.com/lhackel-tub/ConfigILM) -> A configurable framework for Image-Language Models within pytorch with a focus on Visual Question Answering for Remote Sensing. 📺 YouTube: [AICube auf EO-Lab - ConfigILM Python-Bibliothek](https://www.youtube.com/watch?v=eKGmVtkJjF0)
* 🟢 [EarthNets](https://earthnets.nicepage.io/) -> includes a database of 400 baseline models, and tutorial examples of common deep learning tasks on satellite imagery
* 🟢 [mmsegmentation](https://github.com/open-mmlab/mmsegmentation) -> Semantic Segmentation Toolbox with support for many remote sensing datasets including LoveDA, Potsdam, Vaihingen & iSAID
* 🟢 [Myria3D](https://github.com/IGNF/myria3d) -> Myria3D is a deep learning library designed with a focused scope: the multiclass semantic segmentation of large scale, high density aerial Lidar points cloud.
* 🟢 [Open3D-ML](https://github.com/isl-org/Open3D-ML) -> Open3D-ML focuses on applications such as semantic point cloud segmentation and provides pretrained models that can be applied to common tasks as well as pipelines for training. It works with TensorFlow and PyTorch.
* 🟢 [DELTA](https://github.com/nasa/delta) -> Deep Earth Learning, Tools, and Analysis, by NASA is a framework for deep learning on satellite imagery, based on Tensorflow & using MLflow for tracking experiments
* 🟢 [pytorch_eo](https://github.com/earthpulse/pytorch_eo) -> aims to make Deep Learning for Earth Observation data easy and accessible to real-world cases and research alike
* 🟢 [AiTLAS](https://github.com/biasvariancelabs/aitlas) -> implements state-of-the-art AI methods for exploratory and predictive analysis of satellite images
* 🟢 [SemanticSeg4EO](https://github.com/aleguillou1/SemanticSeg4EO) -> A unified PyTorch framework for semantic segmentation from remote sensing imagery
* 🟢 [lucid-yolo](https://github.com/Borda/lucid-YOLO) -> independent PyTorch Lightning implementation of YOLO26 methods for detection, instance segmentation and oriented boxes, with a keypoint task and ONNX export. Paper: [Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models](https://arxiv.org/abs/2606.03748)
* 🟢 [detr-geo](https://github.com/gpriceless/detr-geo) -> Python package for RF-DETR object detection on satellite and aerial GeoTIFFs, with tiled inference, fine-tuning and georeferenced vector export.
* 🟡 [segmentation_gym](https://github.com/Doodleverse/segmentation_gym) -> A neural gym for training deep learning models to carry out geoscientific image segmentation, uses keras. 📺 YouTube: [Satellite image segmentation using the Doodleverse segmentation gym with Dan Buscombe](https://youtu.be/0I1TOOGfdZ0) · *Setup targets Python 3.10 specifically.*
* 🟡 [torchrs](https://github.com/isaaccorley/torchrs) -> PyTorch implementation of popular datasets and models in remote sensing · *Current PyTorch compatibility is unclear.*
* 🟡 [pytorch-enhance](https://github.com/isaaccorley/pytorch-enhance) -> Open-source Library of Image Super-Resolution Models, Datasets, and Metrics for Benchmarking or Pretrained Use · *Current PyTorch compatibility is unclear.*
* 🟡 [GeoTorchAI](https://github.com/DataSystemsLab/GeoTorchAI) -> A Deep Learning and Scalable Data Processing Framework for Raster and Spatio-Temporal Datasets, uses PyTorch and Apache Sedona · *Requires an older pandas release.*
* 🟡 [EarthLake](https://github.com/polydbms/earthlake/) -> A model lake system for discovering, evaluating, comparing, and operationalizing Earth Observation foundation models in a unified workflow. · *Requires an OpenAI API key.*
* 🟡 [PaddleRS](https://github.com/PaddlePaddle/PaddleRS) -> remote sensing image processing development kit based on PaddlePaddle. For English see README_EN.md · *Requires an older OpenCV build.*
* 🟡 [mmrotate](https://github.com/open-mmlab/mmrotate) -> Open-source toolbox for rotated object detection which is great for detecting randomly oriented objects in huge satellite images · *Match legacy MMCV and MMDetection versions.*
* 🟡 [DeepHyperX](https://github.com/eecn/Hyperspectral-Classification) -> A Python/pytorch tool to perform deep learning experiments on various hyperspectral datasets · *Commercial use has separate terms.*
* 🟡 [NGVEO](https://github.com/ESA-PhiLab/NGVEO) -> applying convolutional neural networks (CNN) to Earth Observation (EO) data from Sentinel 1 and 2 using python and PyTorch · *Legacy rasterio and scikit-learn pins.*
* 🟡 [chip-n-scale-queue-arranger by developmentseed](https://github.com/developmentseed/chip-n-scale-queue-arranger) -> an orchestration pipeline for running machine learning inference at scale. · *Deployment requires an AWS account.*
* 🟡 [fastai-serving](https://github.com/developmentseed/fastai-serving) -> Serve fastai models in Docker for use with chip-n-scale. · *Current fastai export compatibility is unclear.*
* 🟡 [TorchSat](https://github.com/sshuair/torchsat) is an open-source deep learning framework for satellite imagery analysis based on PyTorch (no activity since June 2020) · *Current torchvision compatibility is unclear.*
* 🟡 [DeepNetsForEO](https://github.com/nshaud/DeepNetsForEO) -> Uses SegNET for working on remote sensing images using deep learning (no activity since 2019) · *Commercial use requires separate licensing.*
* 🟡 [RoboSat](https://github.com/mapbox/robosat) -> semantic segmentation on aerial and satellite imagery. Extracts features such as: buildings, parking lots, roads, water, clouds (no longer maintained) · *Current Docker image compatibility is unclear.*
* 🟡 [DeepOSM](https://github.com/trailbehind/DeepOSM) -> Train a deep learning net with OpenStreetMap features and satellite imagery (no activity since 2017) · *Requires AWS credentials and legacy Docker tooling.*
* 🟡 [Rapid (MapWithAI)](https://github.com/meta/Rapid) -> AI-assisted road mapping for OpenStreetMap. Part of [Open-Mapping-At-Facebook](https://github.com/facebookmicrosites/Open-Mapping-At-Facebook) · *Saving edits requires an OpenStreetMap account.*
* 🟡 [terragpu](https://github.com/nasa-cisto-ai/terragpu) -> Python library to process and classify remote sensing imagery by means of GPUs and AI/ML · *CUDA libraries require separate installation.*
* 🟡 [EOTorchLoader](https://github.com/ndavid/EOTorchLoader) -> Pytorch dataloader and pytorch lightning datamodule for Earth Observation imagery · *Current Lightning compatibility is unclear.*
* 🟡 [satellighte](https://github.com/canturan10/satellighte) -> an image classification library that consist state-of-the-art deep learning methods, using PyTorch Lightning · *Requires PyTorch 1.13.*
* 🟡 [rsi-semantic-segmentation](https://github.com/xdu-jjgs/rsi-semantic-segmentation) -> A unified PyTorch framework for semantic segmentation from remote sensing imagery, in pytorch, uses DeepLabV3ResNet · *Compatible timm version is unclear.*
* 🟡 [ODEON landcover](https://github.com/IGNF/odeon-landcover) -> a set of command-line tools performing semantic segmentation on remote sensing images (aerial and/or satellite) with as many layers as you wish · *Segmentation CLI requires the legacy branch.*
* 🟡 [aitlas-arena](https://github.com/biasvariancelabs/aitlas-arena) -> An open-source benchmark framework for evaluating state-of-the-art deep learning approaches for image classification in Earth Observation (EO) · *Requires a separate AiTLAS installation.*
* 🟡 [raster4ml](https://github.com/remotesensinglab/raster4ml) -> A geospatial raster processing library for machine learning · *Match GDAL and rasterio builds manually.*
* 🟡 [moonshine](https://github.com/moonshinelabs-ai/moonshine) -> a Python package that makes it easier to train models on remote sensing data like satellite imagery · *Requires an older segmentation backend.*

# Image dataset creation
Many datasets on kaggle & elsewhere have been created by screen-clipping Google Maps or browsing web portals. The tools below are to create datasets programatically
* 🟢 [MapTilesDownloader](https://github.com/AliFlux/MapTilesDownloader) -> A super easy to use map tiles downloader built using Python
* 🟢 [satpy](https://github.com/pytroll/satpy) -> a python library for reading and manipulating meteorological remote sensing data and writing it to various image and data file formats
* 🟢 [aereo](https://github.com/frandorr/aereo) -> A plugin-based satellite data extraction framework for producing grid-aligned, analysis-ready GeoTIFFs locally or on AWS Lambda
* 🟢 [OpenSarToolkit](https://github.com/ESA-PhiLab/OpenSarToolkit) -> High-level functionality for the inventory, download and pre-processing of Sentinel-1 data in the python language
* 🟢 [eoreader](https://github.com/sertit/eoreader) -> Remote-sensing opensource python library reading optical and SAR sensors, loading and stacking bands, clouds, DEM and index in a sensor-agnostic way
* 🟢 [img2dataset](https://github.com/rom1504/img2dataset) -> Easily turn large sets of image urls to an image dataset. Can download, resize and package 100M urls in 20h on one machine
* 🟢 [xlandsat](https://github.com/compgeolab/xlandsat) -> A Python package for handling Landsat scenes from EarthExplorer with xarray
* 🟢 [terragon](https://github.com/drnhhl/terragon) -> Terragon is a Python library to download and process satellite imagery from multiple sources such as Microsoft Planetary Computer, Google Earth Engine and Copernicus Data Space Ecosystem
* 🟢 [mapcv](https://github.com/tahamukhtar20/mapcv) -> configuration-driven tool for creating leakage-safe computer-vision datasets from geospatial imagery and vector or raster labels, with Sentinel-2, STAC, GeoTIFF, OpenStreetMap and Google Earth Engine support.
* 🟡 [jimutmap](https://github.com/Jimut123/jimutmap) -> get enormous amount of high resolution satellite images from apple / google maps quickly through multi-threading · *Compatibility with current Chrome is unclear.*
* 🟡 [google-maps-downloader](https://github.com/yildirimcagatay34/google-maps-downloader) -> A short python script that downloads satellite imagery from Google Maps · *No clear software licence.*
* 🟡 [ExtractSatelliteImagesFromCSV](https://github.com/thewati/ExtractSatelliteImagesFromCSV) -> extract satellite images using a CSV file that contains latitude and longitude, uses mapbox · *Requires a Mapbox account.*
* 🟡 [GEES2Downloader](https://github.com/cordmaur/GEES2Downloader) -> Downloader for GEE S2 bands · *Requires Earth Engine access.*
* 🟡 [felicette](https://github.com/plant99/felicette) -> Satellite imagery for dummies. Generate JPEG earth imagery from coordinates/location name with publicly available satellite data · *Legacy rasterio and STAC dependencies.*
* 🟡 [Easy Landsat Download](https://github.com/dgketchum/Landsat578) · *Only historical Collection 1 scenes are available.*
* 🟡 [A simple python scrapper to get satellite images of Africa, Europe and Oceania's weather using the Sat24 website](https://github.com/luistripa/sat24-image-scrapper) · *Current Sat24 scraping support is unclear.*
* 🟡 [RGISTools](https://github.com/spatialstatisticsupna/RGISTools) -> Tools for Downloading, Customizing, and Processing Time Series of Satellite Images from Landsat, MODIS, and Sentinel · *Deprecated package with outdated download integrations.*
* 🟡 [DeepSatData](https://github.com/michaeltrs/DeepSatData) -> Automatically create machine learning datasets from satellite images · *Licence restricts commercial use.*
* 🟡 [landsat_ingestor](https://github.com/landsat-pds/landsat_ingestor) -> Scripts and other artifacts for landsat data ingestion into Amazon public hosting · *Current ingestion setup is undocumented.*
* 🟡 [GIBS-Downloader](https://github.com/spaceml-org/GIBS-Downloader) -> a command-line tool which facilitates the downloading of NASA satellite imagery and offers different functionalities in order to prepare the images for training in a machine learning pipeline · *Requires separate GDAL command-line tools.*
* 🟡 [eodag](https://github.com/CS-SI/eodag) -> Earth Observation Data Access Gateway · *Some downloads require provider credentials.*
* 🟡 [pylandsat](https://github.com/yannforget/pylandsat) -> Search, download, and preprocess Landsat imagery · *Current Landsat catalogue support is unclear.*
* 🟡 [lsru](https://github.com/loicdtx/lsru) -> Query and Order Landsat Surface Reflectance data via ESPA · *Requires credentials and a legacy inventory API.*
* 🟡 [deepsentinel-osm](https://github.com/Lkruitwagen/deepsentinel-osm) -> A repository to generate land cover labels from OpenStreetMap · *Legacy Flask and database dependencies.*
* 🟡 [ohsome2label](https://github.com/GIScience/ohsome2label) -> Historical OpenStreetMap (OSM) Objects to Machine Learning Training Samples · *Imagery providers may require a token.*
* 🟡 [Label Maker](https://github.com/developmentseed/label-maker) -> Pair OpenStreetMap QA tiles with satellite imagery and save training data as an `.npz` file. Successor to [skynet-data](https://github.com/developmentseed/skynet-data). · *OSM tile downloads need confirmation.*
* 🟡 [sentinel2tools](https://github.com/QuantuMobileSoftware/sentinel2tools) -> downloading & basic processing of Sentinel 2 imagesry. Read [Sentinel2tools: simple lib for downloading Sentinel-2 satellite images](https://medium.com/geekculture/sentinel2tools-simple-lib-for-downloading-sentinel-2-satellite-images-f8a6be3ee894) · *Requires a Google API key.*
* 🟡 [Aerial-Satellite-Imagery-Retrieval](https://github.com/chiragkhandhar/Aerial-Satellite-Imagery-Retrieval) -> A program using Bing maps tile system to automatically download Aerial / Satellite Imagery given a lat/lon bounding box and level of detail · *Current Bing tile access is unclear.*
* 🟡 [google-maps-at-88-mph](https://github.com/doersino/google-maps-at-88-mph) -> Google Maps keeps old satellite imagery around for a while – this tool collects what's available for a user-specified region in the form of a GIF · *Historical tile availability varies.*
* 🟡 [srtmDownloader](https://github.com/Abdi-Ghasem/srtmDownloader) -> Python library (multi-threaded) for retrieving SRTM elevation map of CGIAR-CSI · *Elevation download endpoint needs confirmation.*
* 🟡 [ImageDatasetViz](https://github.com/vfdev-5/ImageDatasetViz) -> create a mosaic of images in a dataset for previewing purposes · *Current image library compatibility is unclear.*
* 🟡 [landsatlinks](https://github.com/ernstste/landsatlinks) -> A simple CLI interface to generate download urls for Landsat Collection 2 Level 1 product bundles · *Requires a USGS application token.*
* 🟡 [pyeo](https://github.com/clcr/pyeo) -> a set of portable, extensible and modular Python scripts for machine learning in earth observation and GIS, including downloading, preprocessing, creation of base layers, classification and validation. · *Copernicus downloads require an account.*
* 🟡 [metaearth](https://github.com/bair-climate-initiative/metaearth) -> Download and access remote sensing data from any platform · *Requires a provider API key.*
* 🟡 [geoget](https://github.com/mnpinto/geoget) -> Download geodata for anywhere in Earth via ladsweb.modaps.eosdis.nasa.gov · *Requires an Earthdata token.*
* 🟡 [geeml](https://github.com/Geethen/geeml) -> A python package to extract Google Earth Engine data for machine learning · *Requires Earth Engine access.*
* 🟡 [tms2geotiff](https://github.com/gumblex/tms2geotiff) -> Download tiles from Tile Map Server (online maps) and make a large geo-referenced image · *Tile service configuration needs checking.*
* 🟡 [s2-chips](https://github.com/tharlestsa/s2-chips) -> efficiently extracts satellite imagery chips from Sentinel-2 datasets based on given geo-coordinates from a GeoJSON file. Uses Ray for parallel processing · *Compatible Ray environment is unclear.*
* 🟡 [geetiles](https://github.com/rramosp/geetiles) -> download Google Earth Engine datasets to tiles as geotiff arrays · *Requires Earth Engine access.*
* 🟡 [geefetch](https://github.com/gbelouze/geefetch) -> A library/CLI to download data from Google Earth Engine. · *Requires Earth Engine access.*
* 🔴 [sentinelsat](https://github.com/sentinelsat/sentinelsat) -> Search and download Copernicus Sentinel satellite images · *SciHub closed and CDSE downloads are unsupported.*
* 🔴 [SentinelDownloader](https://github.com/cordmaur/SentinelDownloader) -> a high level wrapper to the SentinelSat that provides an object oriented interface, asynchronous downloading, quickview & simpler searching methods · *Copernicus SciHub has closed.*
* 🔴 [Sentinel-2 satellite tiles images downloader from Copernicus](https://github.com/flaviostutz/sentinelloader) -> Minimizes data download and combines multiple tiles to return a single area of interest · *Granule downloads target the retired Copernicus Hub.*
* 🔴 [landsatxplore](https://github.com/yannforget/landsatxplore) -> Search and download Landsat scenes from EarthExplorer · *USGS retired the password login endpoint.*
* [Export thumbnails from Earth Engine](https://gorelick.medium.com/fast-er-downloads-a2abd512aa26)

# Image chipping/tiling & merging predictions
Due to the large size of raw images, it is often necessary to chip or tile them into smaller patches before annotation and training. Similarly, models typically make predictions on these smaller patches, and it is essential to merge these predictions to reconstruct the full-sized image accurately.
* 🟢 [image_slicer](https://github.com/samdobson/image_slicer) -> Split images into tiles. Join the tiles back together
* 🟢 [tiler by nuno-faria](https://github.com/nuno-faria/tiler) -> split images into tiles and merge tiles into a large image
* 🟢 [tiler by the-lay](https://github.com/the-lay/tiler) -> N-dimensional NumPy array tiling and merging with overlapping, padding and tapering
* 🟢 [geotile](https://github.com/iamtekson/geotile) -> python library for tiling the geographic raster data
* 🟢 [GeoPatch](https://github.com/Hejarshahabi/GeoPatch) -> generating patches from remote sensing data
* 🟢 [split_raster](https://github.com/cuicaihao/split_raster) -> Creates a tiled output from an input raster dataset. pip installable
* 🟢 [SAHI](https://github.com/obss/sahi) -> Utilities for performing sliced inference and generating merged predictions.
* 🟢 [Supervision](https://github.com/roboflow/supervision) -> Process detections, including rotated bounding boxes. See the [documentation](https://supervision.roboflow.com/latest/).
* 🟢 [geo2ml](https://github.com/mayrajeo/geo2ml) -> Python library and module for converting earth observation data to be suitable for machine learning models, Converting vector data to COCO and YOLO formats and creating required dataset files, Rasterizing polygon geometries for semantic segmentation tasks, Tiling larger rasters and shapefiles into smaller patches
* 🟢 [FlipnSlide](https://github.com/elliesch/flipnslide) -> a concise tiling and augmentation strategy to prepare large scientific images for use with GPU-enabled algorithms. Outputs PyTorch-ready preprocessed datasets from a single large image.
* 🟢 [segmenteverygrain](https://github.com/zsylvester/segmenteverygrain) -> implements merging of segmentation predictions with patching and weighted merging in `predict_big_image`
* 🟢 [stacchip](https://github.com/Clay-foundation/stacchip) -> Dynamically create image chips from STAC items
* 🟢 [seamless-seg](https://github.com/Multihuntr/seamless-seg) -> Removes tiling artifacts created from stitching together adjacent tiles in large segmentation tasks.
* 🟢 [tree-detection-framework](https://github.com/open-forest-observatory/tree-detection-framework) -> Detect tree crowns in geospatial rasters using pretrained models and merge predictions with PolyGoneNMS.
* 🟢 [geodataset](https://github.com/hugobaudchon/geodataset) -> tools for cutting rasters and their labels into smaller tiles. Provides datasets compatible with pytorch.
* 🟢 [MultiClean](https://github.com/DPIRD-DMA/MultiClean) -> morphological cleaning of multiclass 2D numpy arrays (segmentation masks and classification rasters)
* 🟢 [sam-mosaic](https://github.com/osmarluiz/sam-mosaic) -> SAM2-based zero-shot segmentation of very large satellite, aerial and drone images using tiled multi-pass inference and boundary-aware segment merging. Paper: [Remote SAMsing: From Segment Anything to Segment Everything](https://arxiv.org/abs/2605.00256)
* 🟢 [ManyPred](https://github.com/DPIRD-DMA/ManyPred) -> tiled and batched dense inference for PyTorch models, with weighted overlap blending, nodata handling, and optional GeoTIFF I/O.
* 🟡 [xbatcher](https://github.com/pangeo-data/xbatcher) -> Xbatcher is a small library for iterating xarray DataArrays in batches. The goal is to make it easy to feed xarray datasets to machine learning libraries such as Keras · *Cached batches fail current Zarr tests.*
* 🟡 [GeoTagged_ImageChip](https://github.com/Hejarshahabi/GeoTagged_ImageChip) -> A simple script to create geo tagged image chips from high resolution RS iamges for training deep learning models such as Unet · *Notebook environment is unspecified.*
* 🟡 [geotiff-crop-dataset](https://github.com/tayden/geotiff-crop-dataset) -> A Pytorch Dataloader for tif image files that dynamically crops the image · *Current PyTorch compatibility is unclear.*
* 🟡 [Train-Test-Validation-Dataset-Generation](https://github.com/salarghaffarian/Train-Test-Validation-Dataset-Generation) ->  app to crop images and create small patches of a large image e.g. Satellite/Aerial Images, which will then be used for training and testing Deep Learning models specifically semantic segmentation models · *Standalone guide targets Python 3.7.*
* 🟡 [satproc](https://github.com/dymaxionlabs/satproc) -> Python library and CLI tools for processing geospatial imagery for ML · *Requires Python below 3.11.*
* 🟡 [Sliding Window](https://github.com/adamrehn/slidingwindow) ->  break large images into a series of smaller chunks · *Current NumPy compatibility is unclear.*
* 🟡 [patchify](https://github.com/dovahcrow/patchify.py) -> A library that helps you split image into small, overlappable patches, and merge patches into original image · *Requires NumPy 1.x.*
* 🟡 [split-rs-data](https://github.com/Youssef-Harby/split-rs-data) -> Divide remote sensing images and their labels into data sets of specified size · *Container pins legacy GDAL 3.2.2.*
* 🟡 [image-reconstructor-patches](https://github.com/marijavella/image-reconstructor-patches) -> Reconstruct Image from Patches with a Variable Stride · *Current Pillow compatibility is unclear.*
* 🟡 [rpc_cropper](https://github.com/carlodef/rpc_cropper) -> A small standalone tool to crop satellite images and their RPC · *No clear software licence.*
* 🟡 [ImageTilingUtils](https://github.com/vfdev-5/ImageTilingUtils) -> Minimalistic set of image reader agnostic tools to easily iterate over large images · *Image reader setup is left to users.*
* 🟡 [image-bbox-slicer](https://image-bbox-slicer.readthedocs.io/en/latest/) -> slice images and their bounding box annotations into smaller tiles, both into specific sizes and into any arbitrary number of equal parts · *Current Pillow compatibility is unclear.*
* 🟡 [PolyGoneNMS](https://github.com/WolodjaZ/PolyGoneNMS) -> efficient region-level nonmax-suppression (NMS) · *Packaged build has reported metadata issues.*
* 🟡 [EarthObservationTiles](https://github.com/SBCV/EarthObservationTiles) -> Divides a set of earth observation images with inhomogeneous properties into tiles with consistent real world extent. Provides refined control over tile granularity, tile stride, and image boundary alignment (e.g. to perform a tile-specific data augmentation during training). Overlapping segmentation labels may be fused and stored as geojson files. · *No clear software licence.*

## Image processing, handling, manipulation & post-processing
* 🟢 [Pillow is the Python Imaging Library](https://pillow.readthedocs.io/en/stable/) -> this will be your go-to package for image manipulation in python
* 🟢 [opencv-python](https://github.com/opencv/opencv-python) is pre-built CPU-only OpenCV packages for Python
* 🟢 [kornia](https://github.com/kornia/kornia) is a differentiable computer vision library for PyTorch, like openCV but on the GPU. Perform image transformations, epipolar geometry, depth estimation, and low-level image processing such as filtering and edge detection that operate directly on tensors. Includes [GPU augmentation](https://kornia.readthedocs.io/en/latest/augmentation.html).
* 🟢 [tifffile](https://github.com/cgohlke/tifffile) -> Read and write TIFF files
* 🟢 [imagehash](https://github.com/JohannesBuchner/imagehash) -> Image hashes tell whether two images look nearly identical
* 🟢 [fake-geo-images](https://github.com/up42/fake-geo-images) -> A module to programmatically create geotiff images which can be used for unit tests
* 🟢 [imagededup](https://github.com/idealo/imagededup) -> Finding duplicate images made easy! Uses perceptual hashing
* 🟢 [activeloopai Hub](https://github.com/activeloopai/hub) -> The fastest way to store, access & manage datasets with version-control for PyTorch/TensorFlow. Works locally or on any cloud. Scalable data pipelines.
* 🟢 [sewar](https://github.com/andrewekhalel/sewar) -> All image quality metrics you need in one package
* 🟢 [rasterix](https://github.com/xarray-contrib/rasterix) -> a cross-platform utility built around the GDAL library and the Qt framework designed to process geospatial raster data
* 🟢 [datumaro](https://github.com/openvinotoolkit/datumaro) -> Dataset Management Framework, a Python library and a CLI tool to build, analyze and manage Computer Vision datasets
* 🟢 [FireCube](https://eumetsat.github.io/firecube/) -> A plugin-based batch ingestion CLI for turning Earth Observation products into analysis-ready data cubes
* 🟢 [telluric](https://github.com/satellogic/telluric) -> a Python library to manage vector and raster geospatial data in an interactive and easy way
* 🟢 [pyjeo](https://github.com/ec-jrc/jeolib-pyjeo) -> a library for image processing for geospatial data implemented in JRC Ispra, with [paper](https://www.mdpi.com/2220-9964/8/10/461)
* 🟢 [vpv](https://github.com/kidanger/vpv) -> Image viewer designed for image processing experts
* 🟢 [large_image](https://github.com/girder/large_image) -> Python modules to work with large multiresolution images
* 🟢 [pysat](https://github.com/pysat/pysat) -> a package providing a simple and flexible interface for downloading, loading, cleaning, managing, processing, and analyzing scientific measurements
* 🟢 [georeader](https://github.com/spaceml-org/georeader) -> a package to process raster data from different satellite missions
* 🟢 [rico-hdl](https://github.com/kai-tub/rico-hdl) -> A fast and easy-to-use Remote sensing Image format COnverter for High-throughput Deep-Learning (rico-hdl)
* 🟢 [rastereasy](https://github.com/pythonraster/rastereasy/) -> simplify geospatial workflows by offering tools for reading and processing raster and vector files, resampling, cropping, reprojecting, stacking, filtering, etc
* 🟢 [Smoothify](https://github.com/DPIRD-DMA/Smoothify) -> A Python package for smoothing and refining geometries derived from raster data classifications
* 🟢 [contourrs](https://github.com/isaaccorley/contourrs) -> Fast raster polygonization with Arrow export — pure Rust, zero GDAL
* 🟢 [Crop Sequence Boundaries](https://github.com/taylor-geospatial/crop-sequence-boundaries-v2) -> An open-source pipeline that converts USDA Cropland Data Layer rasters into field-level crop sequence boundary polygons.
* 🟢 [cuGeo](https://github.com/NVIDIA/cugeo) -> NVIDIA GPU-accelerated libraries for vector geometry, raster processing and coordinate transformations; in developer preview.
* 🟡 [xtiff](https://github.com/BodenmillerGroup/xtiff) -> A small Python 3 library for writing multi-channel TIFF stacks · *Current tifffile compatibility is unclear.*
* 🟡 [geotiff](https://github.com/Open-Source-Agriculture/geotiff) -> A noGDAL tool for reading and writing geotiff files · *Requires the Zarr 2.12 series.*
* 🟡 [geolabel-maker](https://github.com/makinacorpus/geolabel-maker) -> combine satellite or aerial imagery with vector spatial data to create your own ground-truth dataset in the COCO format for deep-learning models · *Requires legacy GDAL and Fiona builds.*
* 🟡 [duplicate-img-detection](https://github.com/mattpodolak/duplicate-img-detection) -> A basic duplicate image detection service using perceptual image hash functions and nearest neighbor search, implemented using faiss, fastapi, and imagehash · *No clear software licence.*
* 🟡 [rmstripes](https://github.com/DHI-GRAS/rmstripes) -> Remove stripes from images with a combined wavelet/FFT approach · *Current PyWavelets compatibility is unclear.*
* 🟡 [Satellite imagery label tool](https://github.com/calebrob6/labeling-tool) -> provides an easy way to collect a random sample of labels over a given scene of satellite imagery · *No clear software licence.*
* 🟡 [Missing-Pixel-Filler](https://github.com/spaceml-org/Missing-Pixel-Filler) -> given images that may contain missing data regions (like satellite imagery with swath gaps), returns these images with the regions filled · *Requires older Pillow and pandas releases.*
* 🟡 [color_range_filter](https://github.com/developmentseed/color_range_filter) -> a script that allows us to find range of colors in images using openCV, and then convert them into geo vectors · *No clear software licence.*
* 🟡 [eo4ai](https://github.com/ESA-PhiLab/eo4ai) -> easy-to-use tools for preprocessing datasets for image segmentation tasks in Earth Observation · *Requires a legacy OpenCV build.*
* 🟡 [sentinelPot](https://github.com/LLeiSong/sentinelPot) -> a python package to preprocess Sentinel 1&2 imagery · *Requires separate SNAP configuration.*
* 🟡 [ImageAnalysis](https://github.com/UASLab/ImageAnalysis) -> Aerial imagery analysis, processing, and presentation scripts. · *OpenCV setup needs manual configuration.*
* 🟡 [rastertodataframe](https://github.com/mblackgeo/rastertodataframe) -> Convert any GDAL compatible raster to a Pandas DataFrame · *Requires legacy GDAL and pandas.*
* 🟡 [yeoda](https://github.com/TUW-GEO/yeoda) -> provides lower and higher-level data cube classes to work with well-defined and structured earth observation data · *Native geospatial dependencies need extra setup.*
* 🟡 [tiles-to-tiff](https://github.com/jimutt/tiles-to-tiff) -> Python script for converting XYZ raster tiles for slippy maps to a georeferenced TIFF image · *GDAL bindings need manual setup.*
* 🟡 [Sniffer](https://github.com/2320sharon/Sniffer) -> A python application for sorting through geospatial imagery · *Setup targets Python 3.6.*
* 🟡 [arop](https://github.com/george-silva/arop) -> Automated Registration and Orthorectification Package · *No clear software licence.*
* 🟡 [satellite_image](https://github.com/dgketchum/satellite_image) -> Python package to process images from Landsat satellites and return geographic information, cloud mask, numpy array, geotiff · *Current Landsat product support is unclear.*
* 🟡 [ResizeRight](https://github.com/assafshocher/ResizeRight) -> The correct way to resize images or tensors. For Numpy or Pytorch (differentiable) · *NumPy resizing has reported padding issues.*
* 🟡 [plcompositor](https://github.com/planetlabs/plcompositor) -> c++ tool from Planet to create seamless and cloudless image mosaics from deep stacks of satellite imagery · *Build and usage instructions are incomplete.*
* 🟡 [sentinel-crop-pipeline](https://github.com/muend/sentinel-crop-pipeline) -> reproducible Sentinel-2 L2A data preparation for crop-classification models: scene discovery, cloud/shadow masking, fixed-size patches, spatially blocked splits and patch-aligned label masks · *Downloads require Copernicus OAuth credentials.*

## Image augmentation packages
Image augmentation is a technique used to expand a training dataset in order to improve ability of the model to generalise
* 🟢 [AugLy](https://github.com/facebookresearch/AugLy) -> A data augmentations library for audio, image, text, and video. By Facebook
* 🟢 [AdverseWeatherSimulation](https://github.com/RicardooYoung/AdverseWeatherSimulation) -> a simulator that generates foggy, rainy, smoky and cloudy image over a clear remote sensing image
* 🟡 [albumentations](https://github.com/albumentations-team/albumentations) -> Fast image augmentation library and an easy-to-use wrapper around other libraries · *Maintenance moved to AlbumentationsX.*
* 🟡 [FoHIS](https://github.com/noahzn/FoHIS) -> Towards Simulating Foggy and Hazy Images and Evaluating their Authenticity · *Python dependencies are incompletely documented.*
* 🟡 [toolbox by ming71](https://github.com/ming71/toolbox) -> various cv tools, such as label tools, data augmentation, label conversion, etc. · *No clear software licence.*
* 🟡 [AstroAugmentations](https://github.com/mb010/AstroAugmentations) -> augmentations designed around astronomical instruments · *Install PyTorch and torchvision separately.*
* 🟡 [Chessmix](https://github.com/matheusbarrosp/chessmix) -> data augmentation method for remote sensing semantic segmentation · *No clear software licence.*
* 🟡 [satellite_object_augmentation](https://github.com/LanaLana/satellite_object_augmentation) -> Object-based augmentation for remote sensing images segmentation via CNN · *No clear software licence.*
* 🟡 [hypernet](https://github.com/ESA-PhiLab/hypernet) -> hyperspectral data augmentation · *Setup targets Python 3.6.*

# SpatioTemporal Asset Catalog specification (STAC)
The STAC specification provides a common metadata specification, API, and catalog format to describe geospatial assets, so they can more easily indexed and discovered.
* 🟢 [franklin](https://github.com/azavea/franklin) -> A STAC/OGC API Features Web Service focused on ease-of-use for end-users.
* 🟢 [pystac](https://github.com/stac-utils/pystac) -> Python library for working with any STAC Catalog
* 🟢 [stac-fastapi](https://github.com/stac-utils/stac-fastapi) -> STAC API implementation with FastAPI
* 🟢 [stac-fastapi-elasticsearch](https://github.com/stac-utils/stac-fastapi-elasticsearch) -> Elasticsearch backend for stac-fastapi
* 🟢 [eoAPI](https://github.com/developmentseed/eoAPI) -> Earth Observation API with STAC + dynamic Raster/Vector Tiler
* 🟢 [xstac](https://github.com/TomAugspurger/xstac) -> Generate STAC Collections from xarray datasets
* 🟢 [odc-stac](https://github.com/opendatacube/odc-stac) -> Load STAC items into xarray Datasets. Process locally or distribute data loading and computation with Dask.
* 🟢 [stac-geoparquet](https://github.com/stac-utils/stac-geoparquet) -> Convert STAC items to geoparquet
* 🟢 [STAC Machine Learning Model (MLM) Extension](https://github.com/stac-extensions/mlm) -> to describe ML models, their training details, and inference runtime requirements. Includes the stac-model Python package.
* 🟢 [stac-mcp](https://github.com/BnJam/stac-mcp) -> An MCP Server for STAC requests
* 🟡 [Intake-STAC](https://github.com/intake/intake-stac) -> Intake-STAC provides an opinionated way for users to load Assets from STAC catalogs into the scientific Python ecosystem. It uses the intake-xarray plugin and supports several file formats including GeoTIFF, netCDF, GRIB, and OpenDAP. · *Search example has reported compatibility problems.*
* 🟡 [sat-utils/sat-search](https://github.com/sat-utils/sat-search) -> Sat-search is a Python 3 library and a command line tool for discovering and downloading publicly available satellite imagery using STAC compliant API · *Current STAC API support is unclear.*
* 🟡 [stacframes](https://github.com/azavea/stacframes) -> A Python library for working with STAC Catalogs via Pandas DataFrames · *Current PySTAC compatibility is unclear.*
* 🟡 [sat-api-pg](https://github.com/developmentseed/sat-api-pg) -> A Postgres backed STAC API · *Legacy Node.js build dependencies.*
* 🟡 [stactools](https://github.com/stac-utils/stactools) -> Command line utility and Python library for STAC · *CLI may require installing requests separately.*
* 🟡 [stackstac](https://github.com/gjoseph92/stackstac) -> Turn a STAC catalog into a dask-based xarray · *Some items lack the expected proj:epsg field.*
* 🟡 [ml-aoi](https://github.com/stac-extensions/ml-aoi) -> An Item and Collection extension to provide labeled training data for machine learning models. Includes a Python extension for PySTAC. · *Python extension setup is incomplete.*
* 🟡 [stac-nb](https://github.com/darrenwiens/stac-nb) -> STAC in Jupyter Notebooks · *Notebook 7 compatibility is unclear.*
* 🟡 [cirrus-geo](https://github.com/cirrus-geo/cirrus-geo) -> a STAC-based processing pipeline · *Deployment requires an AWS account.*
* 🟡 [stac-interactive-search](https://github.com/calebrob6/stac-interactive-search) -> A simple (browser based) UI for searching STAC APIs · *No clear software licence.*
* 🟡 [easystac](https://github.com/cloudsen12/easystac) -> A Python package for simple STAC queries · *Current pystac-client compatibility is unclear.*
* 🟡 [stacmap](https://github.com/aazuspan/stacmap) -> Explore STAC items with an interactive map · *Current STAC library compatibility is unclear.*
* 🟡 [AWS Lambda SenCloud Monitoring](https://github.com/ahuarte47/aws-sencloud-monitoring) -> keep up-to-date your own derived data from the Sentinel-2 COG imagery archive using AWS lambda · *Requires an AWS account.*
* 🟡 [labs-gpt-stac](https://github.com/developmentseed/labs-gpt-stac) -> connect ChatGPT to a STAC API backend · *Requires an OpenAI API key.*
* 🟡 [stac_ipyleaflet](https://github.com/MAAP-Project/stac_ipyleaflet) -> stac_ipyleaflet is a customized version of ipyleaflet built to be an in-jupyter-notebook interactive mapping library that prioritizes access to STAC catalog data · *Default basemaps have reported failures.*
* 🟡 [prefect-planetary-computer](https://github.com/giorgiobasile/prefect-planetary-computer) -> Prefect integrations with Microsoft Planetary Computer · *Current Prefect compatibility is unclear.*
* 🟡 [STAC-RAG](https://github.com/bmcandr/stac-rag-demo) -> how to use LLMs to improve discoverability of Earth observation datasets. · *Requires model API credentials.*
* 🟡 [Planetary Explorer](https://github.com/microsoft/Planetary-Explorer) -> Microsoft’s natural-language application for exploring and visualizing geospatial data, inspired by NASA Earth Copilot. · *Requires an Azure subscription.*
* Spec at https://github.com/radiantearth/stac-spec
* [STAC 1.0.0: The State of the STAC Software Ecosystem](https://medium.com/radiant-earth-insights/stac-1-0-0-software-ecosystem-updates-da4e800a4973)
* [Getting Started with STAC APIs](https://www.azavea.com/blog/2021/04/05/getting-started-with-stac-apis/) intro article
* [SpatioTemporal Asset Catalog API specification](https://github.com/radiantearth/stac-api-spec) -> an API to make geospatial assets openly searchable and crawlable
* [stacindex](https://stacindex.org/) -> STAC Catalogs, Collections, APIs, Software and Tools
* Several useful repos on https://github.com/sat-utils
* [STAC Examples for Nightlights data](https://github.com/developmentseed/nightlights_stac_examples) -> minimal example STAC implementation for the [Light Every Night](https://registry.opendata.aws/wb-light-every-night/) dataset of all VIIRS DNB and DMSP-OLS nighttime satellite data
* Discoverable and Reusable ML Workflows for Earth Observation -> [part 1](https://medium.com/radiant-earth-insights/discoverable-and-reusable-ml-workflows-for-earth-observation-part-1-e198507b5eaa) and [part 2](https://medium.com/radiant-earth-insights/discoverable-and-reusable-ml-workflows-for-earth-observation-part-2-ebe2b4812d5a) with the Geospatial Machine Learning Model Catalog (GMLMC)
* [STAC Label Extension](https://github.com/stac-extensions/label) -> facilitates the integration of labeled Areas of Interest (AOIs) with the STAC for machine learning and other applications.
* [stac-geoparquet-spec](https://github.com/radiantearth/stac-geoparquet-spec) -> specification for storing STAC in GeoParquet.

# OpenStreetMap
[OpenStreetMap](https://www.openstreetmap.org/) (OSM) is a map of the world, created by people like you and free to use under an open license. Quite a few publications use OSM data for annotations & ground truth. Note that the data is created by volunteers and the quality can be variable
* 🟢 [osmnx](https://github.com/gboeing/osmnx) -> Retrieve, model, analyze, and visualize data from OpenStreetMap
* 🟢 [osm-rasterizer](https://github.com/ancazugo/osm-rasterizer) -> Convert OpenStreetMap or OpenHistoricalMap vector features into single-layer categorical or multi-band GeoTIFF rasters using configurable tags, bounds, and resolution.
* 🟢 [overturemaps-py](https://github.com/OvertureMaps/overturemaps-py) -> CLI for extracting OpenStreetMap data and generating GeoJSON
* 🟢 [baremaps](https://github.com/baremaps/baremaps) -> Create custom vector tiles from OpenStreetMap and other data sources with Postgis and Java.
* 🟢 [osm2streets](https://github.com/a-b-street/osm2streets) -> Convert OSM to street networks with detailed geometry
* 🟢 [ohsome-planet](https://github.com/GIScience/ohsome-planet) -> Transform OSM (history) PBF files into GeoParquet. Enrich with OSM changeset metadata and country information.
* 🟡 [prettymaps](https://github.com/marceloprates/prettymaps) -> A small set of Python functions to draw pretty maps from OpenStreetMap data · *Package and repository licences disagree.*
* 🟡 [Identifying Buildings in Satellite Images with Machine Learning and Quilt](https://github.com/jyamaoka/LandUse) -> NDVI & edge detection via gaussian blur as features, fed to TPOT for training with labels from OpenStreetMap, modelled as a two class problem, “Buildings” and “Nature” · *No clear software licence.*
* 🟡 [Import OpenStreetMap data into Unreal Engine 4](https://github.com/ue4plugins/StreetMap) · *Requires an Unreal C++ build.*
* 🟡 [OSMDeepOD](https://github.com/geometalab/OSMDeepOD) ->  perform object detection with retinanet · *Legacy NVIDIA Docker setup.*
* 🟡 [Match Bing Map Aerial Imagery with OpenStreetMap roads](https://github.com/whywww/Aerial-Imagery-and-OpenStreetMap-Retrieval) · *No clear software licence.*
* 🟡 [url-map](https://simonwillison.net/2022/Jun/12/url-map/) -> A tiny web app to create images from OpenStreetMap maps · *No clear software licence.*
* [Joint Learning from Earth Observation and OpenStreetMap Data to Get Faster Better Semantic Maps](https://arxiv.org/abs/1705.06057) -> fusion based architectures and coarse-to-fine segmentation to include the OpenStreetMap layer into multispectral-based deep fully convolutional networks, arxiv paper
* [Computer Vision With OpenStreetMap and SpaceNet — A Comparison](https://medium.com/the-downlinq/computer-vision-with-openstreetmap-and-spacenet-a-comparison-cc70353d0ace)

# QGIS
* 🟢 [QGIS](https://qgis.org/en/site/) -> Open-source desktop GIS for editing, analysing and publishing geospatial information. Supports Python plugins.
* 🟢 [dzetsaka plugin](https://github.com/nkarasiak/dzetsaka) -> classify different kind of vegetation
* 🟢 [Coregistration-Qgis-processing](https://github.com/SMByC/Coregistration-Qgis-processing) -> Qgis processing plugin for image co-registration; projection and pixel alignment based on a target image, uses Arosics
* 🟢 [kart](https://plugins.qgis.org/plugins/kart/) -> provides modern, open source, distributed version-control for geospatial and tabular datasets
* 🟢 [pg_tileserv](https://github.com/CrunchyData/pg_tileserv) -> A very thin PostGIS-only tile server in Go. Takes in HTTP tile requests, executes SQL, returns MVT tiles.
* 🟢 [pg_featureserv](https://github.com/CrunchyData/pg_featureserv) -> Lightweight RESTful Geospatial Feature Server for PostGIS in Go
* 🟢 [Semi-Automatic Classification Plugin](https://github.com/semiautomaticgit/SemiAutomaticClassificationPlugin) -> supervised classification of remote sensing images, providing tools for the download, the preprocessing and postprocessing of images
* 🟢 [EO Time Series Viewer](https://eo-time-series-viewer.readthedocs.io/en/latest/) -> QGIS Plugin to visualize and label raster-based earth observation time series data
* 🟢 [Field Boundary Tools](https://github.com/noahdfreeman/field_boundaries) -> An open-source QGIS workflow for creating agronomic field polygons from public and local vector data.
* 🟡 [DeepLearningTools plugin](https://plugins.qgis.org/plugins/DeepLearningTools/) -> aid training Deep Learning Models · *Current QGIS compatibility is unclear.*
* 🟡 [Mapflow.ai plugin](https://www.gislounge.com/run-ai-mapping-in-qgis-over-high-resolution-satellite-imagery/) -> various models to extract building footprints etc from Maxar imagery · *Requires a Mapflow account.*
* 🟡 [qgis-stac-plugin](https://github.com/stac-utils/qgis-stac-plugin) -> QGIS plugin for reading STAC APIs · *QGIS installation problems have been reported.*
* 🟡 [buildseg](https://github.com/deepbands/buildseg) -> a building extraction plugin of QGIS based on ONNX · *Setup targets an older QGIS Python environment.*
* 🟡 [deep-learning-datasets-maker](https://github.com/deepbands/deep-learning-datasets-maker) -> a QGIS plugin to make datasets creation easier for raster and vector data · *Current QGIS compatibility is unclear.*
* 🟡 [Modzy-QGIS-Plugin](https://github.com/modzy/Modzy-QGIS-Plugin) -> demos Vehicle Detection model · *Requires Modzy service credentials.*
* 🟡 [Plugin for Landcover Classification](https://github.com/atishayjn/QGIS-Plugin) -> capable of implementing machine learning algorithms such as Random forest, SVM and CNN algorithms such as UNET through a simple GUI framework. · *No clear software licence.*
* 🟡 [osm-instance-segmentation](https://github.com/mnboos/osm-instance-segmentation) -> QGIS plugin for finding changes in vector data from orthophotos (i.e. aerial imagery) using tensorflow · *Requires legacy Keras and NumPy.*
* 🟡 [chippy-checker-editor](https://github.com/devglobalpartners/chippy-checker-editor) -> QGIS plugin for viewing and editing labeled remote sensing images · *Current QGIS compatibility is unclear.*
* 🟡 [QGPTAgent](https://github.com/momaabna/QGPTAgent) -> plugin for QGIS that utilizes the advanced natural language processing capabilities of the OpenAI GPT model to automate various processes in QGIS · *Requires an OpenAI API token.*
* 🟡 [Deepness](https://github.com/PUTvision/qgis-plugin-deepness) -> Run segmentation, regression and object detection models in QGIS. · *Check OpenCV and NumPy compatibility in QGIS.*
* 🟡 [jupyter-remote-qgis-proxy](https://github.com/sunu/jupyter-remote-qgis-proxy) -> Run QGIS inside a remote Desktop on Jupyter and open remote data sources · *No clear software licence.*
* 🟡 [LLMFileDescribe](https://github.com/r-wenger/LLMFileDescribe) -> QGIS plugin for AI-powered geospatial data description using local LLMs (Ollama). · *README and licence file disagree.*
* 🟡 [AI Segmentation](https://github.com/TerraLabAI/QGIS_AI-Segmentation) -> click a building or tree on imagery to get its polygon, or name an object to extract all of them; a local mode runs SAM 2.1 on the CPU · *Hosted segmentation requires a free account.*
* 🟡 [AI Agent by TerraLab](https://github.com/TerraLabAI/QGIS_AI-Agent) -> QGIS plugin where an AI agent finds open data such as Sentinel-2, runs the analysis and builds the map from a plain-language task; runs on a hosted service, free tier available · *Agent relies on a hosted service.*
* [Python scripting](https://docs.qgis.org/testing/en/docs/pyqgis_developer_cookbook/intro.html#scripting-in-the-python-console)

# Jupyter
* 🟢 [Jupyter](https://jupyter.org/) -> Run interactive notebooks for satellite imagery analysis.
* 🟢 [jupyterlite](https://jupyterlite.readthedocs.io/en/latest/) -> JupyterLite is a JupyterLab distribution that runs entirely in the browser
* 🟢 [jupyter_compare_view](https://github.com/Octoframes/jupyter_compare_view) -> Blend Between Multiple Images
* 🟢 [folium](https://python-visualization.github.io/folium/quickstart.html) -> display interactive maps in Jupyter notebooks
* 🟢 [jupyter-bbox-widget](https://github.com/gereleth/jupyter-bbox-widget) -> A Jupyter widget for annotating images with bounding boxes
* 🟢 [papermill](https://github.com/nteract/papermill) -> Parameterize, execute, and analyze notebooks
* 🟢 [Fast Dash is an innovative way to deploy your Python code as interactive web apps with minimal changes](https://github.com/dkedar7/fast_dash)
* 🟡 [ipyannotations](https://github.com/janfreyberg/ipyannotations) -> Image annotations in python using jupyter notebooks · *Image annotation controls have reported issues.*
* 🟡 [pigeonXT](https://github.com/dennisbakhuis/pigeonXT) -> create custom image classification annotators within Jupyter notebooks · *Installation issues reported on Python 3.11+.*
* 🟡 [jupyter-innotater](https://github.com/ideonate/jupyter-innotater) -> Inline data annotator for Jupyter notebooks · *Requires JupyterLab 3.*
* 🟡 [mapboxgl-jupyter](https://github.com/mapbox/mapboxgl-jupyter) -> Use Mapbox GL JS to visualize data in a Python Jupyter notebook · *Requires a Mapbox access token.*
* 🟡 [pylabel](https://github.com/pylabel-project/pylabel) -> includes an image labeling tool that runs in a Jupyter notebook that can annotate images manually or perform automatic labeling using a pre-trained model · *Notebook widget compatibility is unclear.*
* 🟡 [jupyterlab-s3-browser](https://github.com/IBM/jupyterlab-s3-browser) -> extension for browsing S3-compatible object storage · *Private buckets require AWS credentials.*
* 🟡 [pretty-jupyter](https://github.com/JanPalasek/pretty-jupyter) -> Creates dynamic html report from jupyter notebook · *Reported failures on Python 3.12 and later.*

## Streamlit
* 🟢 [Streamlit](https://streamlit.io/) -> Build interactive data apps in Python and extend them with custom components.
* 🟢 [streamlit-image-comparison](https://github.com/fcakyon/streamlit-image-comparison) -> compare images with a slider.
* 🟢 [streamlit-folium](https://github.com/randyzwitch/streamlit-folium) -> Streamlit Component for rendering Folium maps
* 🟢 [streamlit-geospatial](https://github.com/giswqs/streamlit-geospatial) -> A multi-page streamlit app for geospatial
* 🟢 [Streamlit-Authenticator](https://github.com/mkhorasani/Streamlit-Authenticator) -> A secure authentication module to validate user credentials in a Streamlit application
* 🟢 [prettymapp](https://github.com/chrieke/prettymapp) -> Create beautiful maps from OpenStreetMap data in a webapp
* 🟢 [mapa-streamlit](https://github.com/fgebhart/mapa-streamlit) -> creating 3D-printable models of the earth surface based on mapa
* 🟡 [cogviewer](https://github.com/mykolakozyr/cogviewer) -> Simple Cloud Optimized GeoTIFF viewer · *Local launch instructions are missing.*
* 🟡 [cogcreator](https://github.com/mykolakozyr/cogcreator) -> Simple Cloud Optimized GeoTIFF Creator. Generates COG from GeoTIFF files. · *Requires matching legacy GDAL libraries.*
* 🟡 [cogvalidator](https://github.com/mykolakozyr/cogvalidator) -> Simple Cloud Optimized GeoTIFF validator · *Requires matching legacy GDAL libraries.*
* 🟡 [example-app-image-comparison](https://github.com/streamlit/example-app-image-comparison) -> Example Streamlit app using the image comparison slider. · *Local launch instructions are incomplete.*
* 🟡 [streamlit-keplergl](https://github.com/chrieke/streamlit-keplergl) -> Streamlit component for rendering kepler.gl maps · *Map rendering needs confirmation.*
* 🟡 [streamlit-light-leaflet](https://github.com/andfanilo/streamlit-light-leaflet) -> Streamlit quick & dirty Leaflet component that sends back coordinates on map click · *Legacy Streamlit component setup.*
* 🟡 [leafmap-streamlit](https://github.com/giswqs/leafmap-streamlit) -> various examples showing how to use streamlit to: create a 3D map using Kepler.gl, create a heat map, display a GeoJSON file on a map, and add a colorbar or change the basemap on a map · *Local setup instructions are incomplete.*
* 🟡 [geemap-apps](https://github.com/giswqs/geemap-apps) -> build a multi-page Earth Engine App using streamlit and geemap · *Requires Earth Engine credentials.*
* 🟡 [geospatial-apps](https://github.com/giswqs/geospatial-apps) -> A collection of streamlit web apps for geospatial applications · *Local launch instructions are incomplete.*
* 🟡 [BirdsPyView](https://github.com/rjtavares/BirdsPyView) -> convert images to top-down view and get coordinates of objects · *Check Streamlit canvas compatibility.*
* 🟡 [Wild fire detection app](https://github.com/yueureka/WildFireDetection) · *Container requires legacy Python and TensorFlow.*
* 🟡 [dvc-streamlit-example](https://github.com/sicara/dvc-streamlit-example) -> how dvc and streamlit can help track model performance during R&D exploration · *Requires Python below 3.10.*
* 🟡 [stacdiscovery](https://github.com/mykolakozyr/stacdiscovery) -> Simple STAC Catalogs discovery tool · *Requires STAC 1.0.0 catalogues.*
* 🟡 [SARveillance](https://github.com/MJCruickshank/SARveillance) -> Sentinel-1 SAR time series analysis for OSINT use · *Conda setup targets Python 3.9.*
* 🟡 [streamlit-template](https://github.com/giswqs/streamlit-template) -> A streamlit app template for geospatial applications · *Local GDAL setup is unclear.*
* 🟡 [streamlit-labelstudio](https://github.com/deneland/streamlit-labelstudio) -> A Streamlit component that provides an annotation interface using the LabelStudio Frontend · *Frontend needs a manual build.*
* 🟡 [streamlit-img-label](https://github.com/lit26/streamlit-img-label) -> a graphical image annotation tool using streamlit. Annotations are saved as XML files in PASCAL VOC format · *Licence scope is unclear.*
* 🟡 [BoulderAreaDetector](https://github.com/pszemraj/BoulderAreaDetector) -> CNN to classify whether a satellite image shows an area would be a good rock climbing spot or not, deployed to streamlit app · *Requires legacy timm and NumPy.*
* 🟡 [streamlit-remotetileserver](https://github.com/banesullivan/streamlit-remotetileserver) -> Easily visualize a remote raster given a URL and check if it is a valid Cloud Optimized GeoTiff (COG) · *GDAL setup needs manual configuration.*
* 🟡 [Streamlit_Image_Sorter](https://github.com/2320sharon/Streamlit_Image_Sorter) -> Generic Image Sorter Interface for Streamlit · *Setup omits pandas and NumPy.*
* 🟡 [Streamlit-Folium + Snowflake + OpenStreetMap](https://github.com/cuulee/streamlit-folium-snowflake-openstreetmap) -> demonstrates the power of Snowflake Geospatial data types and queries combined with Streamlit · *Custom datasets require Snowflake credentials.*
* 🟡 [SatSchool](https://github.com/Spiruel/SatSchool) -> Explore satellite imagery in an educational Streamlit app. · *Requires Earth Engine credentials.*
* 🟡 [brick-kiln-labeling-tool](https://github.com/rishabh-mondal/brick-kiln-labeling-tool) -> a streamlit app to label brick kilns in satellite imagery · *No clear software licence.*
* [Build a useful web application in Python: Geolocating Photos](https://medium.com/spatial-data-science/build-a-useful-web-application-in-python-geolocating-photos-186122de1968) -> Step by Step tutorial using Streamlit, Exif, and Pandas
* [Observing Earth from space with Streamlit](https://blog.streamlit.io/observing-earth-from-space-with-streamlit/) -> Blog post about the SatSchool app.

## Gradio
* 🟢 [gradio_folium](https://github.com/freddyaboulton/gradio_folium) -> Display Interactive Maps Created with Folium, [example](https://huggingface.co/spaces/freddyaboulton/gradio_folium)
* 🟢 [gradio_image_annotator](https://github.com/edgarGracia/gradio_image_annotator) -> annotate images with bounding boxes
* [Developing interactive web apps with gradio and leafmap](https://leafmap.org/notebooks/66_gradio/)

## Agents
* 🟡 [OlmoEarth-Agent](https://github.com/2imi9/OlmoEarth-Agent) -> Drive OlmoEarth Studio from natural-language briefs - on a local LLM, or your own cloud API. · *Requires OlmoEarth Studio access and a key.*
* 🟡 [GeoFaham](https://github.com/microsoft/GeoFaham) -> Python geospatial analysis platform coordinating specialist agents for PostGIS queries, OpenStreetMap features, satellite imagery discovery and raster analysis. Paper: [GeoFaham: Domain-Specialized Multi-Agent Geospatial Analytics for Disaster Response](https://arxiv.org/abs/2611.04977) · *Web map requires an Azure Maps key.*
