import numpy as np

class MultinomialNaiveBayes:
    def __init__(self, alpha=1.0, fit_prior=True):
        self.alpha = alpha
        self.fit_prior = fit_prior

    def fit(self, X, y):
        y = np.asarray(y)

        self.classes_ = np.unique(y)

        n_samples, n_features = X.shape
        n_classes = len(self.classes_)

        self.log_prior_ = np.zeros(n_classes)
        self.log_likelihood_ = np.zeros((n_classes, n_features))

        for i, kelas in enumerate(self.classes_):
            X_kelas = X[y == kelas]
            jumlah_dokumen = X_kelas.shape[0]
            jumlah_fitur = np.asarray(X_kelas.sum(axis=0)).ravel()

            if self.fit_prior:
                prior = jumlah_dokumen / n_samples
            else:
                prior = 1 / n_classes

            self.log_prior_[i] = np.log(prior)

            likelihood = (jumlah_fitur + self.alpha) / (jumlah_fitur.sum() + self.alpha * n_features)

            self.log_likelihood_[i] = np.log(likelihood)

        return self

    def predict_log_posterior(self, X):
        return (
            X @ self.log_likelihood_.T
            + self.log_prior_
        )

    def predict(self, X):
        skor = self.predict_log_posterior(X)
        indeks_kelas = np.argmax(skor, axis=1)

        return self.classes_[indeks_kelas]
    
    
    def predict_proba(self, X):
        skor = self.predict_log_posterior(X)
        skor_stabil = skor - np.max(skor, axis=1, keepdims=True)
        exp_skor = np.exp(skor_stabil)
        probabilitas = exp_skor / np.sum(exp_skor, axis=1, keepdims=True)

        return probabilitas
