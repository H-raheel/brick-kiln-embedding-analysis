// ============================================================
// APAD - AlphaEarth Brick Kiln Embedding Extraction
// Annual area-weighted mean embeddings (2017–2025)
// ============================================================

// 1. Configuration

var sites = ee.FeatureCollection(
  'projects/apad-517103/assets/kiln_polygons'
);

var embeddings = ee.ImageCollection(
  'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'
);

var START_YEAR = 2017;
var END_YEAR = 2025;
var MIN_OVERLAP = 0.5;
var DRIVE_FOLDER = 'APAD_AlphaEarth';

var bands = [];

for (var i = 0; i < 64; i++) {
  bands.push('A' + ('0' + i).slice(-2));
}


// 2. Retrieve annual embeddings

function getAnnualCollection(year, geometry) {
  return embeddings
    .filterBounds(geometry)
    .filterDate(
      ee.Date.fromYMD(year, 1, 1),
      ee.Date.fromYMD(year + 1, 1, 1)
    )
    .select(bands);
}


// 3. Extract area-weighted embeddings for a site

function extractSite(site, year) {

  var geometry = site.geometry();

  // Use the earliest available annual image as the
  // reference grid for spatial consistency across years.
  var reference = ee.Image(
    embeddings
      .filterBounds(geometry)
      .sort('system:time_start')
      .first()
  );

  var projection = reference.select('A00').projection();

  var annualCollection = getAnnualCollection(
    year, geometry
  );

  var annualImage = annualCollection
    .mosaic()
    .setDefaultProjection(projection);

  // Generate pixel-aligned grid cells.
  var grid = geometry.coveringGrid(projection);

  // Calculate the overlap between each pixel and
  // the kiln polygon.
  var overlapGrid = grid.map(function(cell) {

    var cellGeometry = cell.geometry();

    var overlapArea = cellGeometry
      .intersection(geometry, ee.ErrorMargin(0.1))
      .area(0.1);

    var pixelArea = cellGeometry.area(0.1);

    return cell.set({
      overlap_area: overlapArea,
      overlap_fraction: overlapArea.divide(pixelArea)
    });
  });

  // Retain pixels with at least 50% overlap.
  var selectedGrid = overlapGrid.filter(
    ee.Filter.gte('overlap_fraction', MIN_OVERLAP)
  );

  // Rasterize the selected pixel overlap areas.
  var weights = selectedGrid
    .reduceToImage(
      ['overlap_area'],
      ee.Reducer.first()
    )
    .rename('weight')
    .reproject(projection);

  // Ensure all 64 embedding dimensions are valid.
  var validMask = annualImage
    .mask()
    .reduce(ee.Reducer.min());

  var validWeights = weights.updateMask(validMask);

  // Multiply each embedding dimension by its
  // corresponding pixel overlap area.
  var weightedBands = bands.map(function(band) {
    return 'sum_' + band;
  });

  var weightedImage = annualImage
    .multiply(validWeights)
    .rename(weightedBands);

  var pixelCountImage = ee.Image.constant(1)
    .rename('pixel_count')
    .updateMask(validWeights.mask())
    .reproject(projection);

  // Combine weighted embedding bands and metadata.
  var reductionImage = weightedImage
    .addBands(validWeights.rename('total_weight'))
    .addBands(pixelCountImage);

  var reducerOutputs = weightedBands.concat([
    'total_weight',
    'pixel_count'
  ]);

  // Include complete selected pixels in the reduction.
  var reductionRegion = geometry.buffer(20);

  var sums = reductionImage.reduceRegion({
    reducer: ee.Reducer.sum().forEach(reducerOutputs),
    geometry: reductionRegion,
    crs: projection,
    maxPixels: 1e8,
    tileScale: 4
  });

  var totalWeight = ee.Number(
    ee.Algorithms.If(
      sums.get('total_weight'),
      sums.get('total_weight'),
      0
    )
  );

  // Calculate the weighted mean for every dimension.
  var meanValues = ee.List(bands).map(function(band) {

    band = ee.String(band);

    return ee.Algorithms.If(
      totalWeight.gt(0),
      ee.Number(
        sums.get(ee.String('sum_').cat(band))
      ).divide(totalWeight),
      null
    );
  });

  var meanEmbedding = ee.Dictionary.fromLists(
    bands,
    meanValues
  );

  // Calculate coverage metadata.
  var footprintArea = geometry.area(0.1);

  var selectedArea = ee.Number(
    selectedGrid.aggregate_sum('overlap_area')
  );

  var centroid = geometry.centroid(0.1).coordinates();

  var metadata = ee.Dictionary({

    site_id: site.get('site_id'),

    year: year,

    latitude: centroid.get(1),

    longitude: centroid.get(0),

    pixel_count: ee.Algorithms.If(
      sums.get('pixel_count'),
      sums.get('pixel_count'),
      0
    ),

    selected_pixel_count: selectedGrid.size(),

    footprint_area_m2: footprintArea,

    selected_area_m2: selectedArea,

    sampled_area_m2: totalWeight,

    footprint_coverage_pct: selectedArea
      .divide(footprintArea)
      .multiply(100),

    valid_selected_area_pct: ee.Algorithms.If(
      selectedArea.gt(0),
      totalWeight.divide(selectedArea).multiply(100),
      0
    ),

    image_count: annualCollection.size()

  });

  return ee.Feature(
    null,
    metadata.combine(meanEmbedding)
  );
}


// 4. Define CSV columns

var metadataColumns = [
  'site_id',
  'year',
  'latitude',
  'longitude',
  'pixel_count',
  'selected_pixel_count',
  'footprint_area_m2',
  'selected_area_m2',
  'sampled_area_m2',
  'footprint_coverage_pct',
  'valid_selected_area_pct',
  'image_count'
];

var exportColumns = metadataColumns.concat(bands);


// 5. Export one CSV per year

for (var year = START_YEAR; year <= END_YEAR; year++) {

  var annualResults = sites.map(
    (function(currentYear) {
      return function(site) {
        return extractSite(site, currentYear);
      };
    })(year)
  );

  Export.table.toDrive({
    collection: annualResults,
    description: 'kiln_embeddings_' + year,
    folder: DRIVE_FOLDER,
    fileNamePrefix: 'kiln_embeddings_' + year,
    fileFormat: 'CSV',
    selectors: exportColumns
  });
}


// 6. Display study sites

Map.centerObject(sites, 7);

Map.addLayer(
  sites,
  {color: 'red'},
  'Kiln polygons'
);

print('Number of sites:', sites.size());
print('Embedding dimensions:', bands.length);
print('Annual export tasks created.');
