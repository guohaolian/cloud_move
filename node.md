<xarray.Dataset> Size: 3GB
Dimensions:                     (Rows: 5500, Columns: 5500, CldMaskPkedCnst: 7,
                                 RTM_Channels: 5)
Coordinates:
    Latitude                    (Rows, Columns) float32 121MB ...
    Longitude                   (Rows, Columns) float32 121MB ...
Dimensions without coordinates: Rows, Columns, CldMaskPkedCnst, RTM_Channels
Data variables: (12/29)
    StartRow                    int32 4B ...
    StartColumn                 int32 4B ...
    CloudMask                   (Rows, Columns) float32 121MB ...
    CloudMaskBinary             (Rows, Columns) float32 121MB ...
    CloudMaskPackedConstant     float64 8B ...
    CloudMaskPacked             (Rows, Columns, CldMaskPkedCnst) float32 847MB ...
    ...                          ...
    MeanClrSkyOBS_RTM           (RTM_Channels) float32 20B ...
    StdDevClrSkyOBS_RTM         (RTM_Channels) float32 20B ...
    MinAllSkyOBS_RTM            (RTM_Channels) float32 20B ...
    MaxAllSkyOBS_RTM            (RTM_Channels) float32 20B ...
    MeanAllSkyOBS_RTM           (RTM_Channels) float32 20B ...
    StdDevAllSkyOBS_RTM         (RTM_Channels) float32 20B ...
Attributes: (12/36)
    Conventions:                               CF-1.6
    Metadata_Conventions:                      CF-1.6, Unidata Dataset Discov...
    standard_name_vocabulary:                  CF Standard Name Table v76
    institution:                               DOC/NOAA/NESDIS/OSPO > Office ...
    naming_authority:                          gov.noaa.nesdis.nccf
    processing_level:                          NOAA Level 2
    ...                                        ...
    cdm_data_type:                             Full Disk
    Timeline_ID:                               N/A
    geospatial_bounds:                         POLYGON((59.478214 81.05103, -...
    ECM_LUT_NAME:                              v2.0/ecm2_abhi_ops_global_opt.nc
    ECM_PRIOR_NAME:                            v2.0/nb_cloud_mask_modis_prior...
    id:                                        b6c67218-1238-4b4b-be8c-f02132...






StartRow                       () int32
StartColumn                    () int32
AchaMode                       () float64
NumOfQualityFlag               () float32
Shadow_Mask                    ('Rows', 'Columns') float32
Latitude_Pc                    ('Rows', 'Columns') float32
Longitude_Pc                   ('Rows', 'Columns') float32
CldTopTemp                     ('Rows', 'Columns') float32
CldTopPres                     ('Rows', 'Columns') float32
CldTopHght                     ('Rows', 'Columns') float32
CldTopEmss                     ('Rows', 'Columns') float32
CldOptDpth                     ('Rows', 'Columns') float32
CloudHgtQF                     ('Rows', 'Columns') float32
CldHgtFlag                     ('Rows', 'Columns', 'CldHgtFlgCnst') float32
ProcOrder                      ('Rows', 'Columns') float32
Cost                           ('Rows', 'Columns') float32
InverFlag                      ('Rows', 'Columns') float32
TcError                        ('Rows', 'Columns') float32
PcError                        ('Rows', 'Columns') float32
ZcError                        ('Rows', 'Columns') float32
NightTimePixPct                () float32
TerminatorPixPct               () float32
DayTimePixPct                  () float32
TotalCloudPixel                () float64
MinCldTopTemp                  () float32
MaxCldTopTemp                  () float32
MeanCldTopTemp                 () float32
StdDevCldTopTemp               () float32
MinCldTopPres                  () float32
MaxCldTopPres                  () float32
MeanCldTopPres                 () float32
StdDevCldTopPres               () float32
MinCldTopHeight                () float32
MaxCldTopHeight                () float32
MeanCldTopHeight               () float32
StdDevCldTopHeight             () float32
ValidRetrPct                   () float32
MarginalRetrPct                () float32
AttemptFailRetrPct             () float32
NoRetrAttemptPct               () float32
granule_level_quality_flag     () float64