import matplotlib.pyplot as plt
import numpy as np
import os as os

from zipfile import ZipFile
from urllib.request import urlretrieve


ML_100K_URL = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
ML_100K_FILENAME = ML_100K_URL.rsplit('/', 1)[1]
ML_100K_FOLDER = 'ml-100k'

if not os.path.exists(ML_100K_FILENAME):
    print('Downloading %s to %s...' % (ML_100K_URL, ML_100K_FILENAME))
    urlretrieve(ML_100K_URL, ML_100K_FILENAME)

if not os.path.exists(ML_100K_FOLDER):
    print('Extracting %s to %s...' % (ML_100K_FILENAME, ML_100K_FOLDER))
    ZipFile(ML_100K_FILENAME).extractall('.')
import pandas as pd

raw_ratings = pd.read_csv(ML_100K_FOLDER + '/' + 'u.data', sep='\t',
                      names=["user_id", "item_id", "rating", "timestamp"])
print(raw_ratings.head(10))

min_user_id = raw_ratings['user_id'].min()
max_user_id = raw_ratings['user_id'].max()
number_users = max_user_id - min_user_id + 1
print(min_user_id, max_user_id, number_users)

min_item_id = raw_ratings['item_id'].min()
max_item_id = raw_ratings['item_id'].max()
number_items = max_item_id - min_item_id + 1
print(min_item_id, max_item_id, number_items)
from sklearn.model_selection import train_test_split

ratings_train, ratings_test = train_test_split(
    raw_ratings, test_size=0.2, random_state=0)

user_id_train = np.array(ratings_train['user_id'])
item_id_train = np.array(ratings_train['item_id'])
rating_train = np.array(ratings_train['rating'])

user_id_test = np.array(ratings_test['user_id'])
item_id_test = np.array(ratings_test['item_id'])
rating_test = np.array(ratings_test['rating'])
import keras
from tensorflow.keras.layers import Embedding, Flatten, Dense, Dropout
from tensorflow.keras.layers import Dot
from tensorflow.keras.models import Model

# For each sample we input the integer identifiers
# of a single user and a single item
class RegressionModel(Model):
    def __init__(self, embedding_size, number_users, number_items):
        super().__init__()

        self.user_embedding = Embedding(output_dim=embedding_size,
                                        input_dim=number_users + 1,
                                        input_length=1,
                                        name='user_embedding')
        self.item_embedding = Embedding(output_dim=embedding_size,
                                        input_dim=number_items + 1,
                                        input_length=1,
                                        name='item_embedding')

        # The following two layers don't have parameters.
        self.flatten = Flatten()
        self.dot = Dot(axes=1)

    def call(self, inputs):
        user_inputs = inputs[0]
        item_inputs = inputs[1]

        user_vecs = self.flatten(self.user_embedding(user_inputs))
        item_vecs = self.flatten(self.item_embedding(item_inputs))

        y = self.dot([user_vecs, item_vecs])
        return y


model = RegressionModel(64, number_users, number_items)
model.compile(optimizer="adam", loss='mse')
# Training the model
history = model.fit([user_id_train, item_id_train], rating_train,
                    batch_size=64, epochs=10, validation_split=0.1,
                    shuffle=True)
# Plot the loss function during in training and validation processes
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='validation')
plt.ylim(0, 2)
plt.legend(loc='best')
plt.title('Loss');
# Evaluate the model using test data
eval = model.evaluate([user_id_test, item_id_test], rating_test)
print(eval)
# Plot the prediction errors on test set and training set
def plot_predictions(y_true, y_pred):
    plt.figure(figsize=(4, 4))
    plt.xlim(-1, 6)
    plt.xlabel("True rating")
    plt.ylim(-1, 6)
    plt.xlabel("Predicted rating")
    plt.scatter(y_true, y_pred, s=60, alpha=0.01)
    from sklearn.metrics import mean_squared_error
    from sklearn.metrics import mean_absolute_error

    test_preds = model.predict([user_id_test, item_id_test])
    print("Final test MSE: %0.3f" % mean_squared_error(test_preds, rating_test))
    print("Final test MAE: %0.3f" % mean_absolute_error(test_preds, rating_test))
    plot_predictions(rating_test, test_preds)
    train_preds = model.predict([user_id_train, item_id_train])
    print("Final train MSE: %0.3f" % mean_squared_error(train_preds, rating_train))
    print("Final train MAE: %0.3f" % mean_absolute_error(train_preds, rating_train))
    plot_predictions(rating_train, train_preds)
    import os
    # saving the model
    save_dir = "/content/results/"
    # create the save directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    # We will user the TensorFlow SavedModel format because the h5 (HDF5) format doesn't work for subclassed model.
    # Saving the model to HDF5 format requires the model to be a Functional model or a Sequential model.
    model_name = 'keras_movielen_embbeding_01'
    model_path = os.path.join(save_dir, model_name)
    model.save(model_path)
    print('Saved trained model at %s ' % model_path)
    import os

    save_dir = "/content/results/"
    model_name = 'keras_movielen_embbeding_01'
    model_path = os.path.join(save_dir, model_name)
    my_model = keras.models.load_model(model_path)
    print('Load trained model at %s ' % model_path)
    # Evaluate the pretrain model using test data
    eval = my_model.evaluate([user_id_test, item_id_test], rating_test)
    print(eval)
    m_cols = ['item_id', 'title', 'release_date', 'video_release_year', 'imdb_url']
    item_info = pd.read_csv(ML_100K_FOLDER + '/' + 'u.item', sep='|',
                            names=m_cols, usecols=range(5), encoding='latin-1')
    print(item_info.head(10))

    def extract_year(release_date):
        if hasattr(release_date, 'split'):
            components = release_date.split('-')
            if len(components) == 3:
                return int(components[2])
        # Missing value marker
        return 1920

    item_info['release_year'] = item_info['release_date'].map(extract_year)
    from IPython.display import display
    pd.options.display.max_columns = None
    display(item_info)
    item_info.hist('release_year', bins=50)

    def movie_recommendation(user_id, n_top):
        # create a set of item ids that exist in the dataset
        item_ids = range(1, number_items)
        # create a slice that contains all rated items by user_id from the raw_ratings dataframe
        seen_mask = raw_ratings['user_id'] == user_id
        # print(seen_mask)
        seen_movies = list(raw_ratings[seen_mask]['item_id'])
        print("User %d has seen %d movies. List of 20 movies including:" % (user_id, len(seen_movies)))
        count = 0
        for movie in seen_movies[:20]:
            count += 1
            mask = item_info['item_id'] == movie
            title = list(item_info[mask]['title'])
            print('{} {}'.format(count, title[0]))

        # remove all seen movies from item_ids list
        item_ids = list(filter(lambda x: x not in seen_movies, item_ids))

        # convert data to numpy array
        item_ids = np.array(item_ids)
        user_ids = np.zeros_like(item_ids)
        user_ids[:] = user_id

        # predict the rating by user on list of unseen movies
        rating_preds = model.predict([user_ids, item_ids])
        # sort the rating list
        rated_item_ids = np.argsort(rating_preds[:, 0])[::-1].tolist()
        # get top n_highest items
        recommended_items_ids = rated_item_ids[:n_top]
        return [(item_info['title'][movie], rating_preds[movie][0]) for movie in recommended_items_ids]

    user_id = 5
    n_top = 10
    movies = movie_recommendation(user_id, n_top)
    print()
    print('The list of {} recommended movies:'.format(n_top))
    for title, rating in movies:
        print(title, rating)
        weights = model.get_weights()
        user_embeddings = weights[0]
        item_embeddings = weights[1]
        from sklearn.manifold import TSNE

        item_tsne = TSNE(perplexity=30).fit_transform(item_embeddings)

        plt.figure(figsize=(10, 10))
        plt.scatter(item_tsne[:, 0], item_tsne[:, 1]);
        plt.xticks(());
        plt.yticks(());
        plt.show()
        from sklearn.manifold import TSNE

        user_tsne = TSNE(perplexity=30).fit_transform(user_embeddings)

        plt.figure(figsize=(10, 10))
        plt.scatter(user_tsne[:, 0], user_tsne[:, 1]);
        plt.xticks(());
        plt.yticks(());
        plt.show()