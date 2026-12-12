"""Small deterministic checks for the quantitative measurement entry point."""
import numpy as np
import SimpleITK as sitk
from pydicom.dataset import Dataset

from quantitative_roi import hu_candidates, image_of, measure_instance, suvbw_factor


def main():
    ct_values=np.full((15,15,15),-850.,np.float32)
    ct_values[4:11,4:11,4:11]=0
    ct=sitk.GetImageFromArray(ct_values)
    labels=np.zeros(ct_values.shape,np.uint16)
    labels[6:9,6:9,6:9]=7
    labels[6:9,6:9,9:11]=8
    id_image=sitk.GetImageFromArray(labels)
    roi=image_of(labels==7,ct)
    local,_,variants,_=hu_candidates(roi,ct,id_image,7)
    other=sitk.Resample(id_image,local,sitk.Transform(3,sitk.sitkIdentity),
                        sitk.sitkNearestNeighbor,0,sitk.sitkUInt16)
    assert not np.any(variants["edge"] & (sitk.GetArrayViewFromImage(other)==8))
    pet=sitk.GetImageFromArray(np.full(ct_values.shape,3000.,np.float32))
    output=measure_instance(roi,ct,"nodule",instances=id_image,ident=7,pet=pet,scale=.001)
    assert output["hu_mean_original"]==0
    assert output["suv_mean_optimized"]==output["suv_max_optimized"]==3
    ds=Dataset()
    ds.Units="BQML"
    ds.DecayCorrection="START"
    ds.CorrectedImage=["ATTN","DECY"]
    ds.SeriesDate="20260101"
    ds.SeriesTime="130000.5"
    ds.AcquisitionDate="20260101"
    ds.AcquisitionTime="130001.0"
    ds.PatientWeight=70
    agent=Dataset()
    agent.Radiopharmaceutical="FDG"
    agent.RadiopharmaceuticalStartDateTime="20260101120000.5"
    agent.RadionuclideHalfLife=3600
    agent.RadionuclideTotalDose=140000000
    ds.RadiopharmaceuticalInformationSequence=[agent]
    assert suvbw_factor(ds)==.001
    ds.AcquisitionTime="125959"
    try:
        suvbw_factor(ds)
    except ValueError as error:
        assert "later than" in str(error)
    else:
        raise AssertionError("Conflicting acquisition time should be rejected")
    ds.Units="GML"
    assert suvbw_factor(ds)==1.
    print("PASS: native HU, SUVbw, timing rejection and adjacent-instance exclusion")


if __name__=="__main__":
    main()

