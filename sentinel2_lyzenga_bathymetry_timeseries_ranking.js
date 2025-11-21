// Bathymetry from Sentinel-2 using Lyzenga 1978 for a user-defined ROI (e.g., Portrane and South Rush)
// Author: Xavier Monteys | License: CC-BY | Last update: 2025-11-21
// Used in the paper: "Improving Satellite-Derived Bathymetry in Complex Coastal Environments: A Generalised Linear Model and Multi-Temporal Sentinel-2 Approach", MDPI Journal of Remote Sensing
// DESCRIPTION:
// This script performs Lyzenga regression on each Sentinel-2 image in a user-specified date window for your coastal ROI.
// For each image, it fits a multi-band regression between satellite reflectance and field-measured depth (bathy_points).
// Outputs prediction scores (RMSE and R²) for each image, enabling easy selection and ranking of the best scenes for bathymetry mapping.
// Designed for reproducible analysis and flexible application to different sites and time windows.
//
// Requirements (define/import above):
// - var bathy_points:    FeatureCollection, with a depth field (default 'Bathy_MSL')
// - var POI:             Polygon geometry, main region of interest
// - var landmask:        Raster or geometry for masking land/water
//
// Parameters to set below:
// - startDate/endDate:    Image date range (default: 2021-04-01 to 2021-09-30)
// - split:                Training/validation split ratio (default: 0.8/0.2)
// - depthName:            Depth property in bathy_points (default: 'Bathy_MSL')
// - CLOUD_THRES:          Cloud threshold percentage (default: 10)
//
// Main workflow steps:
// 1. Filter Sentinel-2 by date and cloud, mask clouds (QA60 band) in 'cloudArea' (can be same as POI)
// 2. Mask water pixels using 'landmask'
// 3. Split bathymetry points in 'cloudArea' to training/validation
// 4. Run multi-band regression (Lyzenga 1978) for depth estimation
// 5. Compute RMSE, R² for validation; export results to CSV
// 6. Optional: visualize bathy points and cloud cover over time
// ===== Imports recreated from the GEE "Imports" panel =====

var POI = ee.Geometry.Point([-6.094539971062518, 53.50818731549994]);

var landmask = ee.Image(
  'users/xmonteysv/UCD_workshop_Portrane_landmask'
);

var bathy_points = ee.FeatureCollection(
  'projects/ee-xmonteysv/assets/Bathy_10m_backscatter_Lines_train_valid'
);

// === USER PARAMETERS ===
var split = 0.8;
var depthName = 'Bathy_MSL';
var CLOUD_THRES = 10;
var description = 'UCD_workshop_Portrane_SouthRush_bathy_lyzenga';
var assetId = 'UCD_workshop_Portrane_SouthRush_bathy_lyzenga';
// Region of interest for masking results (edit as needed)
var roi = landmask.geometry();
// Region for cloud stats/filtering (can use POI, edit as needed)
var cloudArea = ee.Geometry.Polygon([
  [[-6.137136606626208,53.47602518382153], [-6.037573007993395,53.47602518382153], 
  [-6.037573007993395,53.527077357212676], [-6.137136606626208,53.527077357212676],
  [-6.137136606626208,53.47602518382153]]
]); 

Map.centerObject(cloudArea, 12);
Map.addLayer(cloudArea, {color:"red"}, 'Cloud Filter Area');

// ---- Set time period for image selection ----
var startDate = '2021-04-01';
var endDate = '2021-09-30';

// --- Cloud masking and filtering Sentinel-2 images ---
function maskCloudsAndComputeCoverage(image) {
  var cloudBitMask = 1 << 10; // Bit 10 = clouds
  var qa = image.select('QA60');
  var cloudMask = qa.bitwiseAnd(cloudBitMask).neq(0);
  // % cloud within 'cloudArea'
  var cloudCoverage = cloudMask.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: cloudArea,
    scale: 10,
    maxPixels: 1e9
  }).get('QA60');
  var cloudMaskedImage = image.updateMask(cloudMask.not());
  return cloudMaskedImage.set({'cloudCoverage': ee.Number(cloudCoverage).multiply(100)});
}

// Load and filter Sentinel-2 by date and cloud content over 'cloudArea'
var sentinel2 = ee.ImageCollection('COPERNICUS/S2_SR')
    .filterBounds(cloudArea)
    .filterDate(startDate, endDate);

var cloudMaskedCollection = sentinel2.map(maskCloudsAndComputeCoverage);

var filteredCollection = cloudMaskedCollection.filter(ee.Filter.lte('cloudCoverage', CLOUD_THRES));
print('Filtered Image Collection:', filteredCollection);

// --- Apply landmask ---
function maskPortrane(image) {
  var mask = landmask;
  return image.updateMask(mask).clip(mask.geometry());
}
filteredCollection = filteredCollection.map(maskPortrane);

// --- Prepare bathymetry points, visualize for inspection ---
var bathymetry = ee.FeatureCollection(bathy_points)
          .select(depthName)
          .filterBounds(cloudArea);

var bathyVis = {min:-15, max:6, palette: ['darkred', 'red','orange','green','darkgreen']};
Map.addLayer(bathymetry, bathyVis, 'Bathymetry Heights'); 
print('bathymetry', bathymetry);

// --- Split bathymetry data for training and validation ---
var bathyPoints = ee.FeatureCollection(bathy_points.randomColumn('random').sort('random'));
var bathyTrain = bathyPoints.filter(ee.Filter.lt('random', split));
var bathyValid = bathyPoints.filter(ee.Filter.gte('random', split));
print('bathyTrain', bathyTrain);

//----------------- Lyzenga 1978 Regression -----------------------//
// For each image, train and apply multi-band regression for depth
function regressImage(image) {
  var bands = ['B2', 'B3', 'B4'];
  var logBands = bands.map(function(band) { return 'log_' + band; });
  image = image.addBands(image.select(bands).log().rename(logBands));
  image = image.addBands(ee.Image.constant(1).rename('constant'));
  var predictors = ee.List(logBands).add('constant');
  var training = image.select(predictors).sampleRegions({
    collection: bathyTrain,
    properties: [depthName],
    scale: 10
  });
  var linearRegression = ee.Dictionary(training.reduceColumns({
    reducer: ee.Reducer.linearRegression({numX: 4, numY: 1}),
    selectors: ['constant', 'log_B2', 'log_B3', 'log_B4', depthName]
  }));
  var coefList = ee.Array(linearRegression.get('coefficients')).toList();
  var predicted = (image.select(['log_B2']).multiply(ee.Number(coefList.get(1))))
    .add(image.select(['log_B3']).multiply(ee.Number(coefList.get(2))))
    .add(image.select(['log_B4']).multiply(ee.Number(coefList.get(3))))
    .add(ee.Number(coefList.get(0)))
    .rename('predictedDepth');
  return image.addBands(predicted).set('system:time_start', image.get('system:time_start'));
}
var predictedCollection = filteredCollection.map(regressImage);
print("predictedCollection", predictedCollection);

//---------------------- RMSE Calculation ----------------------//
function calculateRMSE(image) {
  var samples = image.select(['predictedDepth']).sampleRegions({
    collection: bathyValid,
    properties: [depthName],
    scale: 10
  });
  var rmse = ee.Number(samples.map(function(sample) {
    var error = ee.Number(sample.get(depthName)).subtract(ee.Number(sample.get('predictedDepth')));
    return sample.set('squaredError', error.pow(2));
  }).reduceColumns({
    reducer: ee.Reducer.mean(),
    selectors: ['squaredError']
  }).get('mean')).sqrt();
  return image.set('rmse', rmse);
}
var rmseResults = predictedCollection.map(calculateRMSE);
var rmseArray = rmseResults.aggregate_array('rmse');
print('RMSE Results:', rmseArray);

//---------------------- R^2 Calculation ----------------------//
function calculateRSquared(image) {
  var samples = image.select(['predictedDepth']).sampleRegions({
    collection: bathyValid,
    properties: [depthName],
    scale: 10
  });
  var meanDepth = samples.reduceColumns(ee.Reducer.mean(), [depthName]).get('mean');
  var ssTotal = samples.map(function(sample) {
    var depth = ee.Number(sample.get(depthName));
    return ee.Feature(null, {'squaredTotal': depth.subtract(meanDepth).pow(2)});
  }).reduceColumns(ee.Reducer.sum(), ['squaredTotal']).get('sum');
  var ssResidual = samples.map(function(sample) {
    var depth = ee.Number(sample.get(depthName));
    var predictedDepth = ee.Number(sample.get('predictedDepth'));
    return ee.Feature(null, {'squaredResidual': depth.subtract(predictedDepth).pow(2)});
  }).reduceColumns(ee.Reducer.sum(), ['squaredResidual']).get('sum');
  var rSquared = ee.Number(1).subtract(ee.Number(ssResidual).divide(ssTotal));
  return image.set('rSquared', rSquared);
}
var rsquaredCollection = predictedCollection.map(calculateRSquared);
var r2Array = rsquaredCollection.aggregate_array('rSquared');
print('RSquared Results:', r2Array);

// Export the statistical summary (CSV) for each image to Drive for further analysis
Export.table.toDrive({
  collection: rsquaredCollection,
  description: 'Export_Lyzv4',
  fileFormat: 'CSV'
});

//----------------- Cloud Coverage Plotting (Optional) --------------//
function computeCloudCoverage(image) {
  var cloudBitMask = 1 << 10;
  var qa = image.select('QA60');
  var cloudMask = qa.bitwiseAnd(cloudBitMask).neq(0);
  var cloudCoverage = cloudMask.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: cloudArea,
    scale: 10,
    maxPixels: 1e9
  }).get('QA60');
  var timeStamp = image.get('system:time_start');
  return image.set({'cloudCoverage': ee.Number(cloudCoverage).multiply(100), 'timeStamp': timeStamp});
}
var cloudCoverageCollection = sentinel2.map(computeCloudCoverage);
var cloudCoverageInfo = cloudCoverageCollection.aggregate_array('cloudCoverage');
print('Cloud Coverage Information:', cloudCoverageInfo);
var timeStamps = cloudCoverageCollection.aggregate_array('timeStamp');
print('Timestamps:', timeStamps);

var cloudCoverageFeatures = cloudCoverageCollection.map(function(image) {
  return ee.Feature(null, {
    'cloudCoverage': image.get('cloudCoverage'),
    'timeStamp': image.get('timeStamp')
  });
});
var chart = ui.Chart.feature.byFeature(cloudCoverageFeatures, 'timeStamp', 'cloudCoverage')
  .setOptions({
    title: 'Cloud Coverage Over Cloud Filter Area Between Selected Dates',
    hAxis: {title: 'Date'},
    vAxis: {title: 'Cloud Coverage (%)'},
    lineWidth: 2,
    pointSize: 4
  });
print(chart);
