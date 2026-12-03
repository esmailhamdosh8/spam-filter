# Put the dataset here

Download **SMS Spam Collection Dataset** from Kaggle:
https://www.kaggle.com/uciml/sms-spam-collection-dataset

Unzip it and place the file here so the path is:

    data/raw/spam.csv

The project reads that file as-is (it is latin-1 encoded and has columns
`v1` = label, `v2` = text, plus a few empty unnamed columns). Nothing needs to be
edited by hand.

The dataset was assembled by Almeida, Gomez Hidalgo and Yamakami (2011). If you
publish your project, cite it:

> Almeida, T.A., Gomez Hidalgo, J.M., Yamakami, A. *Contributions to the Study of
> SMS Spam Filtering: New Collection and Results.* Proceedings of the 2011 ACM
> Symposium on Document Engineering (DocEng'11).
