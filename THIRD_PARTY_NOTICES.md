# Third-party notices

## MATLAB tracking reference

The original RFS Filters project credited Ángel F. García-Fernández's
[MTT](https://github.com/Agarciafernandez/MTT) for its MATLAB-to-Python
translation. We retain the [upstream notice](https://github.com/Agarciafernandez/MTT/blob/master/license.txt)
here to acknowledge that lineage.

```text
Copyright (c) 2019, Angel F. Garcia-Fernandez
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the distribution

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## External software and data

The dependencies in [pyproject.toml](pyproject.toml) are installed separately.
Their own licenses apply. This repository includes a hand-written example of
the nuScenes file format. Obtain [nuScenes data](https://www.nuscenes.org/nuscenes)
and [detector outputs](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md#baselines)
from their providers under the applicable terms.

The project license applies to Liping Bai's contributions. Historical snapshots
contain separate third-party projects and resources under their original terms.
For example, the old covariance table credited
[mahalanobis_3d_multi_object_tracking](https://github.com/eddyhkchiu/mahalanobis_3d_multi_object_tracking).
The current [nuScenes settings](rfs_filters/nuscenes/settings.py) use independent
illustrative noise scales. No external covariance table is distributed here.
